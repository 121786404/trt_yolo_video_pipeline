#!/usr/bin/env python3
"""Export supported YOLO detection models to TensorRT-YOLO ONNX and IxRT."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]


@dataclass(frozen=True)
class ModelSpec:
    directory: str
    weight_name: str
    exporter: str
    shared_weight: Path


MODELS = {
    "yolov8s": ModelSpec(
        "yolov8",
        "yolov8s.pt",
        "ultralytics",
        Path("/mnt/share/2/models/TensorRT-YOLO/yolov8s/yolov8s.pt"),
    ),
    "yolov5s": ModelSpec(
        "yolov5",
        "yolov5s.pt",
        "yolov5",
        Path("/mnt/share/2/models/TensorRT-YOLO/yolov5/yolov5s.pt"),
    ),
    "yolo11m": ModelSpec(
        "yolo11",
        "yolo11m.pt",
        "ultralytics",
        Path("/mnt/share/2/models/TensorRT-YOLO/yolo11m/yolo11m.pt"),
    ),
    "yolo26l": ModelSpec(
        "yolo26",
        "yolo26l.pt",
        "ultralytics",
        Path("/mnt/share/2/models/TensorRT-YOLO/yolo26l/yolo26l.pt"),
    ),
}


YOLOV5_EXPORT_LAUNCHER = r"""
import runpy
import sys
import torch

original_load = torch.load

def trusted_load(*args, **kwargs):
    # Official YOLOv5 v7 checkpoints contain pickled model classes. PyTorch
    # 2.6+ defaults weights_only=True, so opt out for this trusted checkpoint.
    kwargs.setdefault("weights_only", False)
    return original_load(*args, **kwargs)

torch.load = trusted_load
export_script = sys.argv[1]
sys.argv = [export_script, *sys.argv[2:]]
runpy.run_path(export_script, run_name="__main__")
"""


def run(
    command: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        env=env,
        check=True,
    )


def remove_if_exists(path: Path) -> None:
    if path.exists():
        print(f"remove old file: {path}", flush=True)
        path.unlink()


def copy_weights(spec: ModelSpec, model_dir: Path, explicit: Path | None) -> Path:
    destination = model_dir / spec.weight_name
    source = explicit or spec.shared_weight
    if explicit and not explicit.is_file():
        raise FileNotFoundError(f"weights not found: {explicit}")
    if source.is_file() and source.resolve() != destination.resolve():
        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    if destination.is_file():
        return destination

    if spec.exporter == "yolov5":
        raise FileNotFoundError(
            f"classic YOLOv5 weights not found at {source}; pass --weights"
        )

    from ultralytics import YOLO

    model_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    try:
        os.chdir(model_dir)
        YOLO(spec.weight_name)
    finally:
        os.chdir(old_cwd)
    if not destination.is_file():
        raise FileNotFoundError(f"Ultralytics did not create {destination}")
    return destination


def export_ultralytics(
    weights: Path,
    raw_onnx: Path,
    export_batch: int,
    height: int,
    width: int,
    opset: int,
) -> None:
    from ultralytics import YOLO

    old_cwd = Path.cwd()
    try:
        os.chdir(weights.parent)
        model = YOLO(str(weights))
        exported = model.export(
            format="onnx",
            imgsz=[height, width],
            batch=export_batch,
            dynamic=True,
            simplify=True,
            opset=opset,
            nms=False,
            half=False,
            device="cpu",
        )
    finally:
        os.chdir(old_cwd)

    exported_path = Path(exported).resolve()
    if exported_path != raw_onnx.resolve():
        shutil.move(str(exported_path), str(raw_onnx))


def prepare_yolov5_root(explicit_root: Path | None, temporary_root: Path) -> Path:
    if explicit_root:
        export_script = explicit_root / "export.py"
        if not export_script.is_file():
            raise FileNotFoundError(f"YOLOv5 export.py not found under {explicit_root}")
        return explicit_root

    root = temporary_root / "yolov5"
    run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            "v7.0",
            "https://github.com/ultralytics/yolov5.git",
            str(root),
        ]
    )
    return root


def export_yolov5(
    weights: Path,
    raw_onnx: Path,
    export_batch: int,
    height: int,
    width: int,
    opset: int,
    yolov5_root: Path | None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="yolov5-export-") as temp:
        root = prepare_yolov5_root(yolov5_root, Path(temp))
        run(
            [
                sys.executable,
                "-c",
                YOLOV5_EXPORT_LAUNCHER,
                str(root / "export.py"),
                "--weights",
                str(weights),
                "--imgsz",
                str(height),
                str(width),
                "--batch-size",
                str(export_batch),
                "--dynamic",
                "--include",
                "onnx",
                "--opset",
                str(opset),
                "--simplify",
            ],
            cwd=root,
        )

    exported = weights.with_suffix(".onnx")
    if not exported.is_file():
        raise FileNotFoundError(f"YOLOv5 exporter did not create {exported}")
    if exported.resolve() != raw_onnx.resolve():
        shutil.move(str(exported), str(raw_onnx))


def trtyolo_environment(root: Path) -> dict[str, str]:
    if not (root / "trtyolo_export/__main__.py").is_file():
        raise FileNotFoundError(f"trtyolo-export source not found: {root}")
    env = os.environ.copy()
    old_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(root) + (os.pathsep + old_path if old_path else "")
    return env


def export_trtyolo(
    raw_onnx: Path,
    trtyolo_onnx: Path,
    trtyolo_root: Path,
    max_dets: int,
    conf_thres: float,
    iou_thres: float,
) -> None:
    run(
        [
            sys.executable,
            "-m",
            "trtyolo_export",
            "-i",
            str(raw_onnx),
            "-o",
            str(trtyolo_onnx),
            "--max-dets",
            str(max_dets),
            "--conf-thres",
            str(conf_thres),
            "--iou-thres",
            str(iou_thres),
            "--simplify",
        ],
        env=trtyolo_environment(trtyolo_root),
    )


def enforce_single_label_nms(path: Path) -> None:
    """Keep only the highest class score per candidate before EfficientNMS.

    Ultralytics detection inference defaults to multi_label=False. TensorRT's
    EfficientNMS consumes a full class-score matrix and otherwise emits the
    same candidate once for every class above the threshold.
    """
    import numpy as np
    import onnx
    import onnx_graphsurgeon as gs
    from onnx import TensorProto

    graph = gs.import_onnx(onnx.load(path))
    changed = False
    for node in graph.nodes:
        if node.op not in {"EfficientNMS_TRT", "EfficientIdxNMS_TRT"}:
            continue
        scores = node.inputs[1]
        max_scores = gs.Variable(
            name=f"{node.name}_single_label_max", dtype=np.float32
        )
        score_mask = gs.Variable(
            name=f"{node.name}_single_label_mask", dtype=np.bool_
        )
        score_mask_float = gs.Variable(
            name=f"{node.name}_single_label_mask_float", dtype=np.float32
        )
        single_label_scores = gs.Variable(
            name=f"{node.name}_single_label_scores", dtype=np.float32
        )
        graph.layer(
            op="ReduceMax",
            name=f"{node.name}_ReduceMaxClass",
            inputs=[scores],
            outputs=[max_scores],
            attrs={"axes": [-1], "keepdims": 1},
        )
        graph.layer(
            op="Equal",
            name=f"{node.name}_SelectMaxClass",
            inputs=[scores, max_scores],
            outputs=[score_mask],
        )
        graph.layer(
            op="Cast",
            name=f"{node.name}_CastClassMask",
            inputs=[score_mask],
            outputs=[score_mask_float],
            attrs={"to": TensorProto.FLOAT},
        )
        graph.layer(
            op="Mul",
            name=f"{node.name}_ApplyClassMask",
            inputs=[scores, score_mask_float],
            outputs=[single_label_scores],
        )
        node.inputs[1] = single_label_scores
        changed = True

    if changed:
        onnx.save(gs.export_onnx(graph.cleanup().toposort()), path)


def validate_onnx(path: Path, expected_outputs: set[str] | None = None) -> str:
    import onnx

    model = onnx.load(path, load_external_data=False)
    if len(model.graph.input) != 1:
        raise ValueError(f"expected one model input in {path}")
    input_tensor = model.graph.input[0]
    dimensions = input_tensor.type.tensor_type.shape.dim
    if not dimensions or not dimensions[0].dim_param:
        raise ValueError(f"batch dimension is not dynamic in {path}")
    outputs = {value.name for value in model.graph.output}
    if expected_outputs and outputs != expected_outputs:
        raise ValueError(f"unexpected outputs in {path}: {sorted(outputs)}")
    return input_tensor.name


def default_plugins() -> list[str]:
    candidates = [
        REPO_ROOT / "build_corex/libtrt_yolo_plugins.so",
        Path("/usr/local/corex/lib64/libixrt_plugin.so"),
        Path("/usr/local/corex/lib64/liboss_ixrt_plugin.so"),
        Path("/usr/local/lib/python3.12/dist-packages/ixrt/lib/libixrt_plugin.so"),
        Path("/usr/local/lib/python3.12/dist-packages/ixrt/lib/liboss_ixrt_plugin.so"),
    ]
    return [str(path) for path in candidates if path.is_file()]


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    input_name: str,
    max_batch: int,
    opt_batch: int,
    height: int,
    width: int,
    precision: str,
    plugins: list[str],
) -> None:
    command = [
        "ixrtexec",
        "--onnx",
        str(onnx_path),
        "--min_shape",
        f"{input_name}:1x3x{height}x{width}",
        "--opt_shape",
        f"{input_name}:{opt_batch}x3x{height}x{width}",
        "--max_shape",
        f"{input_name}:{max_batch}x3x{height}x{width}",
        "--precision",
        precision,
        "--save_engine",
        str(engine_path),
    ]
    if plugins:
        command.extend(["--plugins", *plugins])
    run(command)


def parse_args(default_model: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLO detection PT through TensorRT-YOLO to a dynamic IxRT engine."
    )
    parser.add_argument(
        "--model",
        choices=["all", *MODELS],
        default=default_model or "all",
    )
    parser.add_argument("--weights", type=Path, help="Override weights for a single model.")
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--export-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--opt-batch", type=int, default=16)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--max-dets", type=int, default=100)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument(
        "--multi-label",
        action="store_true",
        help="Allow one candidate to produce detections for multiple classes.",
    )
    parser.add_argument("--yolov5-root", type=Path)
    parser.add_argument(
        "--trtyolo-export-root",
        type=Path,
        default=Path("/root/code/trtyolo-export"),
    )
    parser.add_argument("--plugins", nargs="*", default=None)
    parser.add_argument("--skip-engine", action="store_true")
    args = parser.parse_args()
    if args.weights and args.model == "all":
        parser.error("--weights requires a single --model")
    if not 1 <= args.opt_batch <= args.max_batch:
        parser.error("--opt-batch must be in [1, --max-batch]")
    return args


def main(default_model: str | None = None) -> None:
    args = parse_args(default_model)
    plugins = default_plugins() if args.plugins is None else args.plugins
    selected = MODELS if args.model == "all" else [args.model]
    expected_outputs = {"num_dets", "det_boxes", "det_scores", "det_classes"}

    for model_name in selected:
        spec = MODELS[model_name]
        model_dir = SCRIPT_DIR / spec.directory
        model_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{model_name}.{args.width}x{args.height}.dynamic"
        raw_onnx = model_dir / f"{stem}.raw.onnx"
        trtyolo_onnx = model_dir / f"{stem}.trtyolo.onnx"
        engine = model_dir / f"{stem}_b{args.max_batch}.engine"
        weights = copy_weights(spec, model_dir, args.weights)

        print(f"\n== Export {model_name} ==", flush=True)
        remove_if_exists(raw_onnx)
        remove_if_exists(trtyolo_onnx)
        remove_if_exists(engine)
        if spec.exporter == "yolov5":
            export_yolov5(
                weights,
                raw_onnx,
                args.export_batch,
                args.height,
                args.width,
                args.opset,
                args.yolov5_root,
            )
        else:
            export_ultralytics(
                weights,
                raw_onnx,
                args.export_batch,
                args.height,
                args.width,
                args.opset,
            )

        validate_onnx(raw_onnx)
        export_trtyolo(
            raw_onnx,
            trtyolo_onnx,
            args.trtyolo_export_root,
            args.max_dets,
            args.conf_thres,
            args.iou_thres,
        )
        if not args.multi_label:
            enforce_single_label_nms(trtyolo_onnx)
        input_name = validate_onnx(trtyolo_onnx, expected_outputs)
        if not args.skip_engine:
            build_engine(
                trtyolo_onnx,
                engine,
                input_name,
                args.max_batch,
                args.opt_batch,
                args.height,
                args.width,
                args.precision,
                plugins,
            )
        print(f"generated: {trtyolo_onnx}", flush=True)
        if not args.skip_engine:
            print(f"generated: {engine}", flush=True)


if __name__ == "__main__":
    main()
