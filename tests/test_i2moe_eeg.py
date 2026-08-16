from __future__ import annotations

import json
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from i2moe_eeg.data import (
    EEG19NpyDataset,
    load_manifest,
    preflight_dataset,
    sampled_indices,
)
from i2moe_eeg.losses import MulticlassFocalLoss, interaction_losses
from i2moe_eeg.metrics import binary_metrics
from i2moe_eeg.model import (
    EEGRegionI2MoE,
    REGION_ENCODER_WEIGHTS,
    RegionEfficientNetV2SEncoder,
)
from i2moe_eeg.regions import (
    EXPERT_NAMES,
    REGION_CHANNELS,
    REGION_NAMES,
    region_metadata,
    split_regions,
)


class RegionContractTests(unittest.TestCase):
    def test_regions_cover_raw_0_to_18_once(self) -> None:
        flattened = [value for indices in REGION_CHANNELS.values() for value in indices]
        self.assertEqual(len(flattened), 19)
        self.assertEqual(set(flattened), set(range(19)))
        self.assertEqual(len(set(flattened)), 19)
        self.assertEqual([len(REGION_CHANNELS[name]) for name in REGION_NAMES], [5, 3, 3, 6, 2])
        self.assertEqual(len(EXPERT_NAMES), 7)
        metadata = region_metadata()
        self.assertIs(metadata["raw_channels_19_and_above_selected"], False)
        self.assertIs(metadata["ecg_or_emg_constructed"], False)
        self.assertIs(metadata["channel_name_sidecar_verified"], False)
        self.assertIs(metadata["raw_channel_mapping_confirmed_by_data_owner"], True)

    def test_impulses_follow_raw_channel_indices(self) -> None:
        eeg = torch.arange(19, dtype=torch.float32).view(19, 1).repeat(1, 3)
        regions = split_regions(eeg)
        for tensor, indices in zip(regions, REGION_CHANNELS.values()):
            self.assertEqual(tensor[:, 0].tolist(), list(indices))


class DatasetTests(unittest.TestCase):
    def test_manifest_reports_duplicates_overlap_and_invalid_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.csv"
            shared = "/data/subject_a/shared.npy"
            pd.DataFrame(
                {
                    "file_path": [shared, shared, "/data/subject_b/val.npy"],
                    "target": [1, 1, 0],
                    "mode": ["Train", "Val", "Val"],
                }
            ).to_csv(path, index=False)
            _, summary = load_manifest(str(path))
            self.assertEqual(summary["duplicate_file_path_rows"], 1)
            self.assertEqual(summary["train_val_exact_path_overlap_rows"], 1)
            self.assertEqual(
                summary["inferred_parent_subject_audit"]["overlap_ids"],
                ["subject_a"],
            )

            invalid = pd.DataFrame(
                {
                    "file_path": ["a.npy", "b.npy"],
                    "target": [0, 1],
                    "mode": ["Train", "Test"],
                }
            )
            invalid.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Unexpected mode"):
                load_manifest(str(path))

    def test_loader_uses_only_first_19_channels_and_right_pads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.npy"
            raw = np.zeros((29, 5), dtype=np.float16)
            for channel in range(29):
                raw[channel] = np.float16((channel + 1) * 1e-3)
            np.save(path, raw)
            frame = pd.DataFrame(
                {"file_path": [str(path)], "target": [1], "mode": ["Train"]}
            )
            dataset = EEG19NpyDataset(
                frame,
                "Train",
                stored_prefix="/unused",
                data_root=temporary,
                target_samples=8,
                eeg_scale_divisor=1e-3,
            )
            eeg, label = dataset[0]
            expected = np.array(raw[:19], copy=True)
            expected /= 1e-3
            self.assertEqual(tuple(eeg.shape), (19, 8))
            self.assertEqual(label, 1)
            self.assertTrue(torch.equal(eeg[:, :5], torch.from_numpy(expected.astype(np.float32))))
            self.assertTrue(torch.equal(eeg[:, 5:], torch.zeros(19, 3)))

            raw[19:] = np.float16(123.0)
            np.save(path, raw)
            changed, _ = dataset[0]
            self.assertTrue(torch.equal(eeg, changed))

    def test_preflight_covers_classes_and_requested_count(self) -> None:
        class TinyDataset:
            labels = np.asarray([0, 0, 1, 0], dtype=np.int64)

            def __len__(self) -> int:
                return len(self.labels)

            def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
                return torch.full((19, 2), float(index)), int(self.labels[index])

        dataset = TinyDataset()
        two = preflight_dataset(dataset, 2)
        self.assertEqual(two["checked"], 2)
        self.assertEqual({item["label"] for item in two["observations"]}, {0, 1})
        four = preflight_dataset(dataset, 4)
        self.assertEqual(four["checked"], 4)

    def test_preprocess_truncates_and_rejects_nonfinite_eeg(self) -> None:
        frame = pd.DataFrame(
            {"file_path": ["unused.npy"], "target": [0], "mode": ["Train"]}
        )
        dataset = EEG19NpyDataset(frame, "Train", "/stored", "/data", target_samples=4)
        raw = np.arange(29 * 7, dtype=np.float32).reshape(29, 7) * 1e-3
        processed = dataset.preprocess(raw)
        self.assertEqual(tuple(processed.shape), (19, 4))
        self.assertTrue(np.array_equal(processed, (raw[:19, :4] / 1e-3).astype(np.float32)))
        raw[18, 1] = np.nan
        with self.assertRaises(FloatingPointError):
            dataset.preprocess(raw)

    def test_sampler_is_deterministic_unique_and_batch_aligned(self) -> None:
        labels = np.asarray([0] * 100 + [1] * 20, dtype=np.int64)
        first, first_stats = sampled_indices(labels, 100, 4, "match_cam", 16, 3, 2)
        second, second_stats = sampled_indices(labels, 100, 4, "match_cam", 16, 3, 2)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(first_stats, second_stats)
        self.assertEqual(len(first), 96)
        self.assertEqual(len(np.unique(first)), len(first))
        self.assertEqual(first_stats["steps"], 6)


class ModelTests(unittest.TestCase):
    @staticmethod
    def tiny_encoder_factory(
        hidden_dim: int, num_patches: int
    ):
        class TinyRegionEncoder(torch.nn.Module):
            def __init__(self, in_channels: int) -> None:
                super().__init__()
                self.network = torch.nn.Conv1d(
                    in_channels, hidden_dim, kernel_size=3, padding=1
                )

            def forward(self, region: torch.Tensor) -> torch.Tensor:
                encoded = self.network(region)
                encoded = torch.nn.functional.adaptive_avg_pool1d(
                    encoded, num_patches
                )
                return encoded.transpose(1, 2).contiguous()

        return lambda _name, in_channels: TinyRegionEncoder(in_channels)

    def build_model(self) -> EEGRegionI2MoE:
        torch.manual_seed(7)
        return EEGRegionI2MoE(
            hidden_dim=32,
            num_patches=4,
            temporal_pool=10,
            num_heads=4,
            fusion_layers=1,
            feedforward_multiplier=2,
            dropout=0.0,
            router_hidden_dim=16,
            router_layers=2,
            router_dropout=0.0,
            router_temperature=2.0,
            pretrained=False,
            region_encoder_factory=self.tiny_encoder_factory(32, 4),
        )

    def test_experts_are_equal_initially_but_do_not_share_parameters(self) -> None:
        model = self.build_model()
        first = dict(model.interaction_experts[0].named_parameters())
        for expert in model.interaction_experts[1:]:
            current = dict(expert.named_parameters())
            self.assertEqual(first.keys(), current.keys())
            for name in first:
                self.assertTrue(torch.equal(first[name], current[name]))
                self.assertNotEqual(first[name].data_ptr(), current[name].data_ptr())

    def test_transformer_layers_initialize_independently_before_expert_sync(self) -> None:
        torch.manual_seed(11)
        model = EEGRegionI2MoE(
            hidden_dim=32,
            num_patches=4,
            temporal_pool=10,
            num_heads=4,
            fusion_layers=2,
            dropout=0.0,
            router_hidden_dim=16,
            router_dropout=0.0,
            pretrained=False,
            region_encoder_factory=self.tiny_encoder_factory(32, 4),
        )
        layers = model.interaction_experts[0].transformer_layers
        first = dict(layers[0].named_parameters())
        second = dict(layers[1].named_parameters())
        self.assertTrue(any(not torch.equal(first[name], second[name]) for name in first))

    def test_shapes_weights_gradients_and_inference_rng(self) -> None:
        model = self.build_model()
        inputs = torch.randn(2, 19, 2000)
        labels = torch.tensor([0, 1])
        model.train()
        output = model(inputs, compute_interactions=True)
        self.assertEqual(tuple(output.logits.shape), (2, 2))
        self.assertEqual(tuple(output.expert_logits.shape), (2, 7, 2))
        self.assertEqual(tuple(output.interaction_weights.shape), (2, 7))
        self.assertEqual(tuple(output.view_logits.shape), (2, 7, 6, 2))
        self.assertTrue(torch.allclose(output.interaction_weights.sum(1), torch.ones(2), atol=1e-6))
        interaction, _ = interaction_losses(output.view_logits)
        loss = MulticlassFocalLoss()(output.logits, labels) + 0.01 * interaction
        loss.backward()
        self.assertEqual(
            [name for name, parameter in model.named_parameters() if parameter.grad is None],
            [],
        )

        model.eval()
        state = torch.get_rng_state().clone()
        with torch.no_grad():
            inference = model(inputs, compute_interactions=False)
        self.assertIsNone(inference.view_logits)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_effnet_region_encoder_uses_v1_and_rgb_mean_stem(self) -> None:
        captured: dict[str, object] = {}

        class FakeEfficientNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                stem = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)
                with torch.no_grad():
                    stem.weight.copy_(
                        torch.arange(stem.weight.numel(), dtype=torch.float32).reshape_as(
                            stem.weight
                        )
                    )
                self.features = torch.nn.Sequential(
                    torch.nn.Sequential(stem),
                    torch.nn.Conv2d(4, 8, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                )
                self.classifier = torch.nn.Sequential(
                    torch.nn.Dropout(0.2), torch.nn.Linear(8, 1000)
                )

        def fake_builder(*, weights):
            backbone = FakeEfficientNet()
            captured["weights"] = weights
            captured["rgb_stem"] = backbone.features[0][0].weight.detach().clone()
            return backbone

        with patch(
            "i2moe_eeg.model.torchvision.models.efficientnet_v2_s",
            side_effect=fake_builder,
        ):
            encoder = RegionEfficientNetV2SEncoder(
                hidden_dim=16,
                num_patches=7,
                dropout=0.0,
                resize_height=32,
                pretrained=True,
                expected_channels=2,
            )
        self.assertEqual(getattr(captured["weights"], "name", None), REGION_ENCODER_WEIGHTS)
        expected_stem = captured["rgb_stem"].mean(dim=1, keepdim=True)
        self.assertTrue(torch.equal(encoder.features[0][0].weight, expected_stem))
        output = encoder(torch.randn(2, 2, 200))
        self.assertEqual(tuple(output.shape), (2, 7, 16))
        self.assertTrue(torch.isfinite(output).all())
        with self.assertRaisesRegex(ValueError, "Expected 2 channels"):
            encoder(torch.randn(1, 3, 200))

    def test_formal_region_encoders_are_copied_once_and_not_shared(self) -> None:
        class FakeRegionEncoder(torch.nn.Module):
            def __init__(self, **kwargs) -> None:
                super().__init__()
                self.expected_channels = kwargs["expected_channels"]
                self.weight = torch.nn.Parameter(torch.randn(1))
                self.hidden_dim = kwargs["hidden_dim"]
                self.num_patches = kwargs["num_patches"]

            def forward(self, region: torch.Tensor) -> torch.Tensor:
                pooled = region.mean(dim=(1, 2), keepdim=False)[:, None, None]
                return (pooled * self.weight).expand(
                    -1, self.num_patches, self.hidden_dim
                )

        with patch(
            "i2moe_eeg.model.RegionEfficientNetV2SEncoder",
            wraps=FakeRegionEncoder,
        ) as constructor:
            model = EEGRegionI2MoE(
                hidden_dim=16,
                num_patches=2,
                num_heads=4,
                fusion_layers=1,
                dropout=0.0,
                router_hidden_dim=8,
                router_dropout=0.0,
                pretrained=True,
            )
        self.assertEqual(constructor.call_count, 1)
        weights = [encoder.weight for encoder in model.region_encoders.values()]
        for current in weights[1:]:
            self.assertTrue(torch.equal(weights[0], current))
            self.assertNotEqual(weights[0].data_ptr(), current.data_ptr())
        metadata = model.architecture_summary()
        self.assertEqual(metadata["region_encoder"], "efficientnet_v2_s")
        self.assertEqual(metadata["region_encoder_weights"], REGION_ENCODER_WEIGHTS)
        self.assertIs(metadata["region_encoders_independent_parameters"], True)


class InteractionLossTests(unittest.TestCase):
    def test_two_logit_focal_matches_binary_focal_contract(self) -> None:
        scores = torch.tensor([-1.4, 0.2, 1.1, -0.7], dtype=torch.float64)
        targets = torch.tensor([0, 1, 1, 0])
        two_logits = torch.stack((torch.zeros_like(scores), scores), dim=1)
        observed = MulticlassFocalLoss(positive_alpha=0.85, gamma=2.0)(
            two_logits, targets
        )
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            scores, targets.to(torch.float64), reduction="none"
        )
        probability = torch.sigmoid(scores)
        p_t = probability * targets + (1.0 - probability) * (1 - targets)
        alpha_t = torch.where(
            targets == 1,
            torch.tensor(0.85, dtype=scores.dtype),
            torch.tensor(0.15, dtype=scores.dtype),
        )
        expected = (alpha_t * (1.0 - p_t).pow(2.0) * bce).mean()
        self.assertTrue(torch.allclose(observed, expected, atol=1e-12, rtol=0))

    def test_hand_constructed_role_losses(self) -> None:
        views = torch.zeros(3, 7, 6, 2)
        # Each uniqueness negative is farther than its four positives, so all
        # five triplet losses are exactly zero with margin 1.
        for expert in range(5):
            views[:, expert, expert + 1, 0] = 2.0
        # Synergy: all corrupted logits point opposite to the intact logits.
        views[:, 5, 0, 0] = 1.0
        views[:, 5, 1:, 0] = -1.0
        # Redundancy: all corrupted logits equal the intact logits.
        views[:, 6, :, 0] = 1.0
        total, components = interaction_losses(views)
        for name in EXPERT_NAMES[:5]:
            self.assertAlmostEqual(float(components[name]), 0.0, places=6)
        self.assertAlmostEqual(float(components["synergy"]), -1.0, places=6)
        self.assertAlmostEqual(float(components["redundancy"]), 0.0, places=6)
        self.assertAlmostEqual(float(total), -1.0 / 7.0, places=6)


class MetricAndLedgerTests(unittest.TestCase):
    def test_probability_equal_to_threshold_is_negative(self) -> None:
        result = binary_metrics(
            np.asarray([0, 1]),
            np.asarray([0.5, 0.5]),
            thresholds=np.asarray([0.5]),
        )
        self.assertEqual(result["fixed_0_5"]["tn"], 1)
        self.assertEqual(result["fixed_0_5"]["fn"], 1)
        self.assertEqual(result["fixed_0_5"]["tp"], 0)
        self.assertEqual(result["fixed_0_5"]["fp"], 0)

    def test_duplicate_metrics_epoch_is_rejected(self) -> None:
        from train_eeg19_i2moe import MODEL_NAME, _metrics_by_epoch

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            record = {"model": MODEL_NAME, "seed": 0, "epoch": 1}
            path.write_text(
                "\n".join([json.dumps(record), json.dumps(record)]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "Duplicate metrics epoch"):
                _metrics_by_epoch(path, SimpleNamespace(seed=0, epochs=2))

    def test_resume_commit_marker_trims_only_uncommitted_next_epoch(self) -> None:
        from train_eeg19_i2moe import (
            MODEL_NAME,
            reconcile_committed_ledger,
        )

        config = {"epochs": 2, "protocol": "fixture"}
        first = {
            "model": MODEL_NAME,
            "seed": 0,
            "epoch": 1,
            "config": config,
            "validation": {"auprc": 0.6},
        }
        uncommitted = {
            "model": MODEL_NAME,
            "seed": 0,
            "epoch": 2,
            "config": config,
            "validation": {"auprc": 0.9},
        }
        checkpoint = {
            "model_name": MODEL_NAME,
            "seed": 0,
            "epoch": 1,
            "config": config,
            "epoch_metrics": first,
            "best_epoch": 1,
            "best_auprc": 0.6,
            "model": {"weight": torch.tensor([1.0])},
        }
        args = SimpleNamespace(seed=0, epochs=2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metrics.jsonl").write_text(
                "\n".join(json.dumps(item) for item in (first, uncommitted)) + "\n",
                encoding="utf-8",
            )
            torch.save(checkpoint, root / "best_auprc.pt")
            torch.save({"weight": torch.tensor([2.0])}, root / "last_model.pt")
            records = reconcile_committed_ledger(root, args, config, checkpoint, 1)
            self.assertEqual(list(records), [1])
            ledger = [
                json.loads(line)
                for line in (root / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(ledger, [first])
            self.assertEqual(
                json.loads((root / "latest_metrics.json").read_text()), first
            )
            last = torch.load(root / "last_model.pt", map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(last["weight"], torch.tensor([1.0])))

    def test_resume_rejects_duplicate_committed_epoch(self) -> None:
        from train_eeg19_i2moe import MODEL_NAME, reconcile_committed_ledger

        config = {"epochs": 2, "protocol": "fixture"}
        first = {
            "model": MODEL_NAME,
            "seed": 0,
            "epoch": 1,
            "config": config,
            "validation": {"auprc": 0.6},
        }
        checkpoint = {
            "model_name": MODEL_NAME,
            "seed": 0,
            "epoch": 1,
            "config": config,
            "epoch_metrics": first,
            "best_epoch": 1,
            "best_auprc": 0.6,
            "model": {"weight": torch.tensor([1.0])},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metrics.jsonl").write_text(
                json.dumps(first) + "\n" + json.dumps(first) + "\n",
                encoding="utf-8",
            )
            torch.save(checkpoint, root / "best_auprc.pt")
            with self.assertRaisesRegex(RuntimeError, "duplicated/out of order"):
                reconcile_committed_ledger(
                    root, SimpleNamespace(seed=0, epochs=2), config, checkpoint, 1
                )

    def test_validator_rejects_old_region_encoder_state_schema(self) -> None:
        from validate_completed_run import _validate_effnet_region_encoder_schema

        schema: dict[str, tuple[int, ...]] = {}
        for name in REGION_NAMES:
            prefix = f"region_encoders.{name}"
            schema[f"{prefix}.features.0.0.weight"] = (24, 1, 3, 3)
            schema[f"{prefix}.features.7.0.weight"] = (1280, 256, 1, 1)
            schema[f"{prefix}.projection.0.weight"] = (128, 1280)
            schema[f"{prefix}.projection.0.bias"] = (128,)
        _validate_effnet_region_encoder_schema(schema, "fixture")
        schema.pop("region_encoders.occipital.features.0.0.weight")
        with self.assertRaisesRegex(ValueError, "EfficientNetV2-S state schema"):
            _validate_effnet_region_encoder_schema(schema, "fixture")


if __name__ == "__main__":
    unittest.main()
