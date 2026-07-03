# coding:utf-8
import argparse
import csv
import math
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image
import yaml

from industrial_inspection.custom_models import create_yolo
from industrial_inspection.paths import BACKGROUND_POOL_DIR, CONFIGS_DIR, DEFAULT_MODEL_PATH, PREPARED_DATA_DIR, PROJECT_ROOT

#这是项目中逻辑最密集的数据处理模块。它负责从原始 NEU-DET YOLO 数据集生成更适合训练的准备版数据集。
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}#支持的图片后缀。
SPLITS = ("train", "val", "test")   #固定为 `train`、`val`、`test`。
OUTPUT_SPLIT_DIR = {"train": "train", "val": "valid", "test": "test"}#输出时把 `val` 映射为 `valid`，符合项目数据目录习惯。
#表示一条 YOLO 标注框，包含类别、中心点、宽高。提供：
@dataclass
class Box:
    cls_id: int
    x: float
    y: float
    w: float
    h: float

    #归一化面积。
    @property
    def area(self) -> float:
        return self.w * self.h

    #长宽比。
    @property
    def aspect_ratio(self) -> float:
        if self.w <= 0 or self.h <= 0:
            return float("inf")
        return max(self.w / self.h, self.h / self.w)
    
    #判断框是否靠近图像边缘。
    def near_edge(self, margin: float) -> bool:
        left = self.x - self.w / 2.0
        right = self.x + self.w / 2.0
        top = self.y - self.h / 2.0
        bottom = self.y + self.h / 2.0
        return left < margin or right > (1.0 - margin) or top < margin or bottom > (1.0 - margin)
    
    #判断框是否在 0 到 1 范围内且宽高有效。
    def is_valid(self) -> bool:
        if self.w <= 0 or self.h <= 0:
            return False
        left = self.x - self.w / 2.0
        right = self.x + self.w / 2.0
        top = self.y - self.h / 2.0
        bottom = self.y + self.h / 2.0
        return 0.0 <= left <= 1.0 and 0.0 <= right <= 1.0 and 0.0 <= top <= 1.0 and 0.0 <= bottom <= 1.0
    
    #转为左上右下坐标。
    def to_xyxy(self) -> Tuple[float, float, float, float]:
        left = self.x - self.w / 2.0
        right = self.x + self.w / 2.0
        top = self.y - self.h / 2.0
        bottom = self.y + self.h / 2.0
        return left, top, right, bottom

#表示原始数据中的一张图及其标签、来源 split、类别集合和框列表。
@dataclass
class Record:
    image_path: Path
    label_path: Path
    source_split: str
    classes: Set[int]
    boxes: List[Box]

#表示输出数据集中的样本，额外记录输出 split 和样本来源，如 base、background、oversample、hard_negative。
@dataclass
class OutputRecord:
    split: str
    image_path: Path
    label_path: Path
    classes: Set[int]
    boxes: List[Box]
    origin: str

#读取数据集 YAML，将 `path`、`train`、`val`、`test` 解析成绝对路径。
def resolve_dataset_config(data_config: Path) -> dict:
    with data_config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    base = config.get("path")
    if base:
        base_path = Path(base)
        if not base_path.is_absolute():
            candidate = (PROJECT_ROOT / base_path).resolve()
            base_path = candidate if candidate.exists() else (data_config.parent / base_path).resolve()
        config["path"] = str(base_path)
    else:
        base_path = None
    for split in SPLITS:
        raw = config.get(split)
        if not raw:
            continue
        p = Path(raw)
        if p.is_absolute():
            resolved = p
        elif base_path:
            resolved = (Path(base_path) / p).resolve()
        else:
            candidate = (PROJECT_ROOT / p).resolve()
            resolved = candidate if candidate.exists() else (data_config.parent / p).resolve()
        config[split] = str(resolved)
    return config

#读取 YOLO txt 标签，转换成 `Box` 列表。
def parse_label_file(label_path: Path) -> List[Box]:
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    boxes: List[Box] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        x, y, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        boxes.append(Box(cls_id=cls_id, x=x, y=y, w=w, h=h))
    return boxes

#读取某个 split 的图片目录，找到对应 `labels` 目录和同名 txt 标签，生成 `Record`。
def load_records(split: str, image_dir: Path) -> List[Record]:
    label_dir = image_dir.parent / "labels"
    if not image_dir.exists():
        raise FileNotFoundError(f"未找到图片目录: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"未找到标注目录: {label_dir}")
    records: List[Record] = []
    image_files = sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    for image_path in image_files:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"缺失标注文件: {label_path}")
        boxes = parse_label_file(label_path)
        classes = {b.cls_id for b in boxes}
        records.append(
            Record(
                image_path=image_path,
                label_path=label_path,
                source_split=split,
                classes=classes,
                boxes=boxes,
            )
        )
    return records
#项目不是简单随机划分，而是尽量保持各类别在 train、val、test 中都有合理分布。

#按比例分配数量，并处理四舍五入后的余数。
def allocate_counts(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    raw = {k: ratios[k] * total for k in SPLITS}
    counts = {k: int(math.floor(raw[k])) for k in SPLITS}
    remain = total - sum(counts.values())
    if remain > 0:
        order = sorted(SPLITS, key=lambda k: raw[k] - counts[k], reverse=True)
        for i in range(remain):
            counts[order[i % len(order)]] += 1
    return counts

#统计每类出现在多少张图片里。
def class_image_counts(records: Iterable[Record], num_classes: int) -> List[int]:
    counts = [0] * num_classes
    for rec in records:
        for c in rec.classes:
            counts[c] += 1
    return counts

#根据当前 split 尺寸缺口和类别缺口，给某条样本选择最合适的 split。
def select_split_for_record(
    rec: Record,
    target_sizes: Dict[str, int],
    current_sizes: Dict[str, int],
    class_targets: Dict[str, List[int]],
    class_current: Dict[str, List[int]],
    rng: random.Random,
) -> str:
    candidates = [s for s in SPLITS if current_sizes[s] < target_sizes[s]]
    if not candidates:
        candidates = list(SPLITS)
    scores: Dict[str, float] = {}
    for split in candidates:
        size_deficit = (target_sizes[split] - current_sizes[split]) / max(target_sizes[split], 1)
        class_deficit = 0.0
        overfill_penalty = 0.0
        if rec.classes:
            for c in rec.classes:
                tgt = max(class_targets[split][c], 1)
                class_deficit += (class_targets[split][c] - class_current[split][c]) / tgt
                overfill_penalty += max(class_current[split][c] + 1 - class_targets[split][c], 0)
        score = class_deficit + 0.25 * size_deficit - 0.05 * overfill_penalty
        scores[split] = score
    max_score = max(scores.values())
    best = [s for s in candidates if abs(scores[s] - max_score) < 1e-9]
    if len(best) == 1:
        return best[0]
    best.sort(key=lambda s: current_sizes[s] / max(target_sizes[s], 1))
    top_size = current_sizes[best[0]] / max(target_sizes[best[0]], 1)
    size_ties = [s for s in best if abs((current_sizes[s] / max(target_sizes[s], 1)) - top_size) < 1e-9]
    return rng.choice(size_ties)

#在修复类别缺失时移动样本。
def move_record_between_splits(
    rec: Record,
    from_split: str,
    to_split: str,
    split_records: Dict[str, List[Record]],
    class_current: Dict[str, List[int]],
    current_sizes: Dict[str, int],
) -> None:
    split_records[from_split].remove(rec)
    split_records[to_split].append(rec)
    current_sizes[from_split] -= 1
    current_sizes[to_split] += 1
    for c in rec.classes:
        class_current[from_split][c] -= 1
        class_current[to_split][c] += 1

#如果某个 split 缺某类样本，就从其他 split 挪一张过来。
def repair_missing_classes(
    num_classes: int,
    split_records: Dict[str, List[Record]],
    class_current: Dict[str, List[int]],
    current_sizes: Dict[str, int],
) -> None:
    for cls_id in range(num_classes):
        for target_split in SPLITS:
            if class_current[target_split][cls_id] > 0:
                continue
            donor_candidates = sorted(
                [s for s in SPLITS if s != target_split and class_current[s][cls_id] > 1],
                key=lambda s: class_current[s][cls_id],
                reverse=True,
            )
            moved = False
            for donor in donor_candidates:
                preferred = []
                backup = []
                for rec in split_records[donor]:
                    if cls_id not in rec.classes:
                        continue
                    if all(class_current[donor][c] > 1 for c in rec.classes):
                        preferred.append(rec)
                    else:
                        backup.append(rec)
                candidates = preferred or backup
                if not candidates:
                    continue
                rec_to_move = candidates[0]
                move_record_between_splits(
                    rec=rec_to_move,
                    from_split=donor,
                    to_split=target_split,
                    split_records=split_records,
                    class_current=class_current,
                    current_sizes=current_sizes,
                )
                moved = True
                break
            if not moved:
                raise RuntimeError(f"无法修复类别缺失: class={cls_id}, split={target_split}")

#完整分层划分流程。
#会优先处理类别更复杂、稀有类别权重更高的样本，降低少数类集中在某一个 split 的风险。
def stratified_split(records: List[Record], num_classes: int, ratios: Dict[str, float], seed: int) -> Dict[str, List[Record]]:
    rng = random.Random(seed)
    total = len(records)
    target_sizes = allocate_counts(total, ratios)
    class_totals = class_image_counts(records, num_classes)
    class_targets: Dict[str, List[int]] = {s: [0] * num_classes for s in SPLITS}
    for cls_id, cls_total in enumerate(class_totals):
        targets = allocate_counts(cls_total, ratios)
        for split in SPLITS:
            class_targets[split][cls_id] = targets[split]

    rarity_weight = {c: 1.0 / max(class_totals[c], 1) for c in range(num_classes)}
    ordered_records = sorted(
        records,
        key=lambda r: (len(r.classes), sum(rarity_weight[c] for c in r.classes), len(r.boxes)),
        reverse=True,
    )

    split_records: Dict[str, List[Record]] = {s: [] for s in SPLITS}
    current_sizes = {s: 0 for s in SPLITS}
    class_current: Dict[str, List[int]] = {s: [0] * num_classes for s in SPLITS}

    for rec in ordered_records:
        split = select_split_for_record(
            rec=rec,
            target_sizes=target_sizes,
            current_sizes=current_sizes,
            class_targets=class_targets,
            class_current=class_current,
            rng=rng,
        )
        split_records[split].append(rec)
        current_sizes[split] += 1
        for c in rec.classes:
            class_current[split][c] += 1

    repair_missing_classes(
        num_classes=num_classes,
        split_records=split_records,
        class_current=class_current,
        current_sizes=current_sizes,
    )
    return split_records

#统计某个记录集合中每类图片数和框数。
def count_distribution(records: Sequence[Record], num_classes: int) -> Tuple[List[int], List[int]]:
    image_counts = [0] * num_classes
    box_counts = [0] * num_classes
    for rec in records:
        for c in rec.classes:
            image_counts[c] += 1
        for box in rec.boxes:
            box_counts[box.cls_id] += 1
    return image_counts, box_counts

#创建输出目录，如 `train/images`、`train/labels`。
def build_output_dirs(output_root: Path) -> Dict[str, Tuple[Path, Path]]:
    mapping: Dict[str, Tuple[Path, Path]] = {}
    for split in SPLITS:
        split_dir_name = OUTPUT_SPLIT_DIR[split]
        img_dir = output_root / split_dir_name / "images"
        lbl_dir = output_root / split_dir_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        mapping[split] = (img_dir, lbl_dir)
    return mapping

#如果目标文件重名，就自动加后缀，避免覆盖。
def unique_dest_path(dest_dir: Path, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 1
    while True:
        candidate = dest_dir / f"{stem}__{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1

#把划分后的图片和标签复制到输出目录，并生成 `OutputRecord`。
def export_base_dataset(split_records: Dict[str, List[Record]], output_root: Path) -> Dict[str, List[OutputRecord]]:
    output_map: Dict[str, List[OutputRecord]] = {s: [] for s in SPLITS}
    dirs = build_output_dirs(output_root)
    for split in SPLITS:
        img_dir, lbl_dir = dirs[split]
        for rec in split_records[split]:
            dst_img = unique_dest_path(img_dir, rec.image_path.name)
            shutil.copy2(rec.image_path, dst_img)
            dst_lbl = lbl_dir / f"{dst_img.stem}.txt"
            shutil.copy2(rec.label_path, dst_lbl)
            output_map[split].append(
                OutputRecord(
                    split=split,
                    image_path=dst_img,
                    label_path=dst_lbl,
                    classes=set(rec.classes),
                    boxes=list(rec.boxes),
                    origin="base",
                )
            )
    return output_map

"""
背景负样本
负样本用于降低误检。
`add_background_images()`：从指定背景图目录中随机复制一定比例的背景图到训练集，并创建空标签文件。
`generate_background_pool_from_dataset()`：从已有有缺陷图片中随机裁剪不与真实框相交的 patch，生成伪背景池。
`normalized_box_to_pixels()` 和 `rect_intersects()` 用于判断裁剪区域是否避开真实缺陷框。
目标是让模型见到更多“没有缺陷但纹理复杂”的图，从而降低把背景误判为缺陷的概率。
"""
def add_background_images(
    output_map: Dict[str, List[OutputRecord]],
    background_source: Optional[Path],
    ratio: float,
    seed: int,
) -> int:
    if not background_source:
        return 0
    if not background_source.exists():
        raise FileNotFoundError(f"背景图目录不存在: {background_source}")
    bg_images = sorted([p for p in background_source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not bg_images:
        raise RuntimeError(f"背景图目录中没有可用图片: {background_source}")

    train_records = output_map["train"]
    defect_train_count = sum(1 for rec in train_records if rec.classes)
    target_bg = int(math.ceil(defect_train_count * ratio))
    if target_bg <= 0:
        return 0

    rng = random.Random(seed + 101)
    img_dir = train_records[0].image_path.parent if train_records else (background_source.parent / "images")
    lbl_dir = img_dir.parent / "labels"
    added = 0
    for i in range(target_bg):
        src = rng.choice(bg_images)
        filename = f"bg_{src.stem}_{i + 1:05d}{src.suffix.lower()}"
        dst_img = unique_dest_path(img_dir, filename)
        shutil.copy2(src, dst_img)
        dst_lbl = lbl_dir / f"{dst_img.stem}.txt"
        dst_lbl.write_text("", encoding="utf-8")
        output_map["train"].append(
            OutputRecord(
                split="train",
                image_path=dst_img,
                label_path=dst_lbl,
                classes=set(),
                boxes=[],
                origin="background",
            )
        )
        added += 1
    return added


def normalized_box_to_pixels(box: Box, width: int, height: int) -> Tuple[int, int, int, int]:
    left = max(0, min(width, int((box.x - box.w / 2.0) * width)))
    right = max(0, min(width, int((box.x + box.w / 2.0) * width)))
    top = max(0, min(height, int((box.y - box.h / 2.0) * height)))
    bottom = max(0, min(height, int((box.y + box.h / 2.0) * height)))
    return left, top, right, bottom


def rect_intersects(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def generate_background_pool_from_dataset(
    records: Sequence[Record],
    output_dir: Path,
    max_samples: int,
    patch_size: int,
    min_image_side: int,
    attempts_per_image: int,
    seed: int,
) -> int:
    if max_samples <= 0:
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 404)
    source_records = [rec for rec in records if rec.boxes]
    rng.shuffle(source_records)
    added = 0

    for rec in source_records:
        if added >= max_samples:
            break
        try:
            with Image.open(rec.image_path) as img:
                image = img.convert("RGB")
        except Exception:
            continue

        width, height = image.size
        if width < min_image_side or height < min_image_side:
            continue

        crop_size = min(patch_size, width, height)
        if crop_size < min_image_side:
            continue

        gt_boxes = [normalized_box_to_pixels(box, width, height) for box in rec.boxes]
        max_x = width - crop_size
        max_y = height - crop_size
        if max_x < 0 or max_y < 0:
            continue

        for attempt in range(attempts_per_image):
            if added >= max_samples:
                break
            x1 = rng.randint(0, max_x) if max_x > 0 else 0
            y1 = rng.randint(0, max_y) if max_y > 0 else 0
            candidate = (x1, y1, x1 + crop_size, y1 + crop_size)
            if any(rect_intersects(candidate, gt_box) for gt_box in gt_boxes):
                continue
            patch = image.crop(candidate)
            filename = f"auto_bg_{rec.image_path.stem}_{attempt + 1:03d}.jpg"
            dst_path = unique_dest_path(output_dir, filename)
            patch.save(dst_path, quality=95)
            added += 1
    return added

"""
少数类过采样
`oversample_classes()` 会对指定类别重复复制训练样本。默认过采样 `pitted_surface` 和 `scratches`。
流程：
1. 找出训练集中包含目标类别的样本。
2. 根据 `oversample_factor` 计算希望达到的样本数量。
3. 随机选择已有样本复制图片和标签。
4. 输出文件名加入 `__os_类别名_编号`，并把来源记录为 `oversample:类别名`。
它不改变标签内容，只通过重复样本提高少数类在训练中的出现频率。
"""
def oversample_classes(
    output_map: Dict[str, List[OutputRecord]],
    target_class_ids: Sequence[int],
    class_names: Sequence[str],
    factor: float,
    seed: int,
) -> Dict[str, int]:
    train_records = output_map["train"]
    rng = random.Random(seed + 202)
    img_dir = train_records[0].image_path.parent
    lbl_dir = img_dir.parent / "labels"
    added_per_class: Dict[str, int] = {}

    for class_id in target_class_ids:
        class_name = class_names[class_id]
        candidates = [rec for rec in train_records if class_id in rec.classes and rec.origin != "background"]
        current = len(candidates)
        desired = int(math.ceil(current * factor))
        need = max(0, desired - current)
        if need == 0 or not candidates:
            added_per_class[class_name] = 0
            continue
        added = 0
        for idx in range(need):
            src = rng.choice(candidates)
            filename = f"{src.image_path.stem}__os_{class_name}_{idx + 1:04d}{src.image_path.suffix.lower()}"
            dst_img = unique_dest_path(img_dir, filename)
            shutil.copy2(src.image_path, dst_img)
            dst_lbl = lbl_dir / f"{dst_img.stem}.txt"
            shutil.copy2(src.label_path, dst_lbl)
            new_record = OutputRecord(
                split="train",
                image_path=dst_img,
                label_path=dst_lbl,
                classes=set(src.classes),
                boxes=list(src.boxes),
                origin=f"oversample:{class_name}",
            )
            train_records.append(new_record)
            candidates.append(new_record)
            added += 1
        added_per_class[class_name] = added
    return added_per_class

#训练 YAML 和统计报告:这些报告用于训练前质量检查和论文统计。

#写出训练用 `neu_det.yaml`，包含 train、val、test 图片路径、类别数和类别名。
def write_dataset_yaml(output_root: Path, class_names: Sequence[str]) -> Path:
    data = {
        "train": str((output_root / "train" / "images").as_posix()),
        "val": str((output_root / "valid" / "images").as_posix()),
        "test": str((output_root / "test" / "images").as_posix()),
        "nc": len(class_names),
        "names": list(class_names),
    }
    yaml_path = output_root / "neu_det.yaml"
    yaml_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return yaml_path

#写出训练用 `neu_det.yaml`，包含 train、val、test 图片路径、类别数和类别名。
def write_distribution_report(
    report_path: Path,
    title: str,
    records_by_split: Dict[str, Sequence[OutputRecord]],
    class_names: Sequence[str],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "split", "class_id", "class_name", "image_count", "box_count"])
        for split in SPLITS:
            image_counts = [0] * len(class_names)
            box_counts = [0] * len(class_names)
            for rec in records_by_split[split]:
                for c in rec.classes:
                    image_counts[c] += 1
                for box in rec.boxes:
                    box_counts[box.cls_id] += 1
            for class_id, class_name in enumerate(class_names):
                writer.writerow([title, split, class_id, class_name, image_counts[class_id], box_counts[class_id]])

#抽取重点类别样本生成审查 CSV，并可复制图片和标签到 `qa/samples`。
def write_audit_sample(
    output_root: Path,
    records_by_split: Dict[str, List[OutputRecord]],
    audit_class_ids: Set[int],
    class_names: Sequence[str],
    sample_size: int,
    seed: int,
    copy_files: bool,
) -> Path:
    pool: List[OutputRecord] = []
    for split in SPLITS:
        for rec in records_by_split[split]:
            if rec.origin != "base":
                continue
            if rec.classes.intersection(audit_class_ids):
                pool.append(rec)
    rng = random.Random(seed + 303)
    rng.shuffle(pool)
    selected = pool[: min(sample_size, len(pool))]

    qa_dir = output_root / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    csv_path = qa_dir / "audit_sample.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "image_path",
                "label_path",
                "focus_classes",
                "focus_box_count",
                "min_area",
                "max_area",
                "mean_area",
                "near_edge_boxes",
                "tiny_boxes",
            ]
        )
        for rec in selected:
            focus_boxes = [b for b in rec.boxes if b.cls_id in audit_class_ids]
            areas = [b.area for b in focus_boxes]
            near_edge = sum(1 for b in focus_boxes if b.near_edge(margin=0.01))
            tiny_boxes = sum(1 for b in focus_boxes if b.area < 0.001)
            focus_classes = sorted({class_names[b.cls_id] for b in focus_boxes})
            writer.writerow(
                [
                    rec.split,
                    str(rec.image_path),
                    str(rec.label_path),
                    ",".join(focus_classes),
                    len(focus_boxes),
                    f"{min(areas):.6f}" if areas else "0",
                    f"{max(areas):.6f}" if areas else "0",
                    f"{(sum(areas) / len(areas)):.6f}" if areas else "0",
                    near_edge,
                    tiny_boxes,
                ]
            )

    if copy_files and selected:
        img_out = qa_dir / "samples" / "images"
        lbl_out = qa_dir / "samples" / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for rec in selected:
            dst_img = unique_dest_path(img_out, rec.image_path.name)
            shutil.copy2(rec.image_path, dst_img)
            dst_lbl = lbl_out / f"{dst_img.stem}.txt"
            shutil.copy2(rec.label_path, dst_lbl)
    return csv_path


"""
标注质量检

函数会生成 `qa/label_review_candidates.csv`，并可复制排名靠前的样本供人工复核。
"""

#计算两个归一化框的 IoU。
def box_iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.to_xyxy()
    bx1, by1, bx2, by2 = b.to_xyxy()
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    union = a.area + b.area - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union

#统计同类框之间 IoU 过高的重复框。
def count_duplicate_pairs(boxes: Sequence[Box], iou_threshold: float) -> int:
    duplicate_pairs = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].cls_id != boxes[j].cls_id:
                continue
            if box_iou(boxes[i], boxes[j]) >= iou_threshold:
                duplicate_pairs += 1
    return duplicate_pairs

#筛选可疑标注样本。
# 可疑原因包括：
"""
- 空标签。
- 无效框。
- 面积极小框。
- 靠边框。
- 过长或过扁框。
- 重复框。
- 命中重点审查类别。
"""
def write_label_review_candidates(
    output_root: Path,
    records_by_split: Dict[str, List[OutputRecord]],
    focus_class_ids: Set[int],
    class_names: Sequence[str],
    tiny_box_threshold: float,
    edge_margin: float,
    elongated_ratio: float,
    duplicate_iou: float,
    sample_size: int,
    copy_files: bool,
) -> Path:
    candidates = []
    for split in SPLITS:
        for rec in records_by_split[split]:
            if rec.origin != "base":
                continue
            invalid_boxes = sum(1 for b in rec.boxes if not b.is_valid())
            tiny_boxes = sum(1 for b in rec.boxes if b.area < tiny_box_threshold)
            near_edge_boxes = sum(1 for b in rec.boxes if b.near_edge(margin=edge_margin))
            elongated_boxes = sum(1 for b in rec.boxes if b.aspect_ratio >= elongated_ratio)
            duplicate_pairs = count_duplicate_pairs(rec.boxes, iou_threshold=duplicate_iou)
            focus_hit = int(bool(rec.classes.intersection(focus_class_ids)))
            empty_label = int(not rec.boxes)

            reasons = []
            if empty_label:
                reasons.append("empty_label")
            if invalid_boxes:
                reasons.append("invalid_box")
            if tiny_boxes:
                reasons.append("tiny_box")
            if near_edge_boxes:
                reasons.append("near_edge")
            if elongated_boxes:
                reasons.append("elongated_box")
            if duplicate_pairs:
                reasons.append("duplicate_box")
            if focus_hit:
                reasons.append("focus_class")
            if not reasons:
                continue

            suspicious_score = (
                empty_label * 5
                + invalid_boxes * 5
                + duplicate_pairs * 4
                + tiny_boxes * 2
                + near_edge_boxes
                + elongated_boxes
                + focus_hit
            )
            candidates.append(
                {
                    "split": rec.split,
                    "image_path": str(rec.image_path),
                    "label_path": str(rec.label_path),
                    "classes": ",".join(sorted(class_names[c] for c in rec.classes)) if rec.classes else "",
                    "box_count": len(rec.boxes),
                    "invalid_boxes": invalid_boxes,
                    "tiny_boxes": tiny_boxes,
                    "near_edge_boxes": near_edge_boxes,
                    "elongated_boxes": elongated_boxes,
                    "duplicate_pairs": duplicate_pairs,
                    "focus_hit": focus_hit,
                    "reasons": ",".join(reasons),
                    "suspicious_score": suspicious_score,
                }
            )

    candidates.sort(
        key=lambda item: (item["suspicious_score"], item["focus_hit"], item["box_count"]),
        reverse=True,
    )

    qa_dir = output_root / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    csv_path = qa_dir / "label_review_candidates.csv"
    fieldnames = [
        "split",
        "image_path",
        "label_path",
        "classes",
        "box_count",
        "invalid_boxes",
        "tiny_boxes",
        "near_edge_boxes",
        "elongated_boxes",
        "duplicate_pairs",
        "focus_hit",
        "reasons",
        "suspicious_score",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidates)

    if copy_files and sample_size > 0 and candidates:
        img_out = qa_dir / "label_review_samples" / "images"
        lbl_out = qa_dir / "label_review_samples" / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for item in candidates[: min(sample_size, len(candidates))]:
            src_img = Path(item["image_path"])
            src_lbl = Path(item["label_path"])
            dst_img = unique_dest_path(img_out, src_img.name)
            shutil.copy2(src_img, dst_img)
            dst_lbl = lbl_out / f"{dst_img.stem}.txt"
            shutil.copy2(src_lbl, dst_lbl)
    return csv_path

"""
 困难负样本挖掘
流程：
1. 遍历困难负样本源目录。
2. 加载指定模型权重。
3. 对每张背景图执行预测。
4. 如果有预测框，则记录最大置信度、平均置信度、预测类别。
5. 按置信度排序，选择前 N 张加入训练集。
6. 为这些图片创建空标签。
7. 写出 `qa/hard_negative_candidates.csv`。
这是一种主动降低误检的训练数据增强策略。

"""
# 用已有模型去检测背景图，如果模型在背景图上预测出了缺陷，
#那么这些背景图就是“容易误检”的困难负样本。
def mine_hard_negatives(
    output_root: Path,
    output_map: Dict[str, List[OutputRecord]],
    hard_negative_source: Optional[Path],
    model_path: Optional[Path],
    class_names: Sequence[str],
    conf: float,
    iou: float,
    imgsz: int,
    max_samples: int,
    device: Optional[str],
) -> Tuple[int, Optional[Path]]:
    if max_samples <= 0 or hard_negative_source is None:#遍历困难负样本源目录。
        return 0, None
    if not hard_negative_source.exists():
        raise FileNotFoundError(f"硬负样本源目录不存在: {hard_negative_source}")
    if model_path is None or not model_path.exists():
        raise FileNotFoundError(f"硬负样本挖掘模型不存在: {model_path}")

    source_images = sorted([p for p in hard_negative_source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not source_images:
        return 0, None
    
    #加载指定模型权重。
    model = create_yolo(model_source=model_path, task="detect")
    candidates = []
    predict_kwargs = {
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "verbose": False,
        "save": False,
        "max_det": 50,
    }
    if device:
        predict_kwargs["device"] = device
    #对每张背景图执行预测。
    for image_path in source_images:
        results = model.predict(source=str(image_path), **predict_kwargs)
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:#如果有预测框，则记录最大置信度、平均置信度、预测类别。
            continue

        confs = [float(v) for v in boxes.conf.tolist()]
        class_ids = [int(v) for v in boxes.cls.tolist()]
        pred_names = []
        for class_id in class_ids:
            if 0 <= class_id < len(class_names):
                pred_names.append(class_names[class_id])
            else:
                pred_names.append(str(class_id))
        top_conf = max(confs)
        candidates.append(
            {
                "source_path": str(image_path),
                "box_count": len(confs),
                "max_conf": top_conf,
                "mean_conf": sum(confs) / len(confs),
                "predicted_classes": ",".join(sorted(set(pred_names))),
            }
        )
    
    candidates.sort(key=lambda item: (item["max_conf"], item["mean_conf"], item["box_count"]), reverse=True)
    selected = candidates[: min(max_samples, len(candidates))]
    img_dir = output_root / "train" / "images"
    lbl_dir = output_root / "train" / "labels"
    added = 0
    for rank, item in enumerate(selected, start=1):
        src_img = Path(item["source_path"])
        filename = f"hn_{rank:04d}_{src_img.stem}{src_img.suffix.lower()}"
        dst_img = unique_dest_path(img_dir, filename)
        shutil.copy2(src_img, dst_img)
        dst_lbl = lbl_dir / f"{dst_img.stem}.txt"
        dst_lbl.write_text("", encoding="utf-8")
        output_map["train"].append(
            OutputRecord(
                split="train",
                image_path=dst_img,
                label_path=dst_lbl,
                classes=set(),
                boxes=[],
                origin="hard_negative",
            )
        )
        item["selected_for_train"] = "yes"
        item["dataset_image_path"] = str(dst_img)
        added += 1

    """
    困难负样本挖掘
    `mine_hard_negatives()` 用已有模型去检测背景图，如果模型在背景图上预测出了缺陷，
    那么这些背景图就是“容易误检”的困难负样本。
    流程：

    1. 遍历困难负样本源目录。
    2. 加载指定模型权重。
    3. 对每张背景图执行预测。
    4. 如果有预测框，则记录最大置信度、平均置信度、预测类别。
    5. 按置信度排序，选择前 N 张加入训练集。
    6. 为这些图片创建空标签。
    7. 写出 `qa/hard_negative_candidates.csv`。
    """
    selected_sources = {item["source_path"] for item in selected}
    for item in candidates:
        if item["source_path"] not in selected_sources:
            item["selected_for_train"] = "no"
            item["dataset_image_path"] = ""

    qa_dir = output_root / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    report_path = qa_dir / "hard_negative_candidates.csv"
    fieldnames = [
        "source_path",
        "box_count",
        "max_conf",
        "mean_conf",
        "predicted_classes",
        "selected_for_train",
        "dataset_image_path",
    ]
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidates)

    return added, report_path


def parse_class_names(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]

"""
CLI 和主流程
`parse_args()` 定义大量命令行参数，包括划分比例、过采样类别、背景图比例、伪背景生成、困难负样本挖掘、审查样本数量等。
`main()` 主流程：
1. 读取并归一化 train、val、test 比例。
2. 读取数据集配置和类别名。
3. 加载所有原始 split 的记录。
4. 执行分层重新划分。
5. 如果是 `--dry-run`，只打印划分统计。
6. 删除并重建输出目录。
7. 复制基础数据集。
8. 执行少数类过采样。
9. 可选生成伪背景池。
10. 添加背景负样本。
11. 可选挖掘困难负样本。
12. 生成审查样本和可疑标注报告。
13. 写训练 YAML 和分布统计报告。
14. 打印最终统计。
"""
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare dataset for reduced false positives and robust fine-tuning.")
    parser.add_argument("--data-config", default=str(CONFIGS_DIR / "datasets" / "neu_det.yaml"))
    parser.add_argument("--output-root", default=str(PREPARED_DATA_DIR))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oversample-classes", default="pitted_surface,scratches")
    parser.add_argument("--oversample-factor", type=float, default=1.7)
    parser.add_argument("--background-source", default=None, help="Folder containing pure background images.")
    parser.add_argument("--background-ratio", type=float, default=0.15, help="Background/train-defect ratio.")
    parser.add_argument("--generate-background-pool", action="store_true", help="Auto-crop pseudo background patches from labeled images.")
    parser.add_argument("--generated-background-dir", default=str(BACKGROUND_POOL_DIR / "generated"), help="Output dir for auto-cropped pseudo backgrounds.")
    parser.add_argument("--generated-background-max-samples", type=int, default=120, help="Maximum pseudo background patches to generate.")
    parser.add_argument("--generated-background-patch-size", type=int, default=256, help="Patch size for pseudo background generation.")
    parser.add_argument("--generated-background-min-side", type=int, default=160, help="Minimum valid pseudo background crop size.")
    parser.add_argument("--generated-background-attempts", type=int, default=10, help="Random crop attempts per image when generating pseudo backgrounds.")
    parser.add_argument("--hard-negative-source", default=str(BACKGROUND_POOL_DIR), help="Folder used to mine hard negatives.")
    parser.add_argument("--hard-negative-model", default=str(DEFAULT_MODEL_PATH), help="Detector weights used to mine hard negatives.")
    parser.add_argument("--hard-negative-conf", type=float, default=0.25, help="Confidence threshold for hard negative mining.")
    parser.add_argument("--hard-negative-iou", type=float, default=0.45, help="NMS IoU threshold for hard negative mining.")
    parser.add_argument("--hard-negative-imgsz", type=int, default=640, help="Inference image size for hard negative mining.")
    parser.add_argument("--hard-negative-max-samples", type=int, default=0, help="Maximum hard negatives to add to train split. Set 0 to disable.")
    parser.add_argument("--hard-negative-device", default=None, help="Device used for hard negative mining, e.g. cpu or 0.")
    parser.add_argument("--audit-classes", default="crazing,rolled_in_scale")
    parser.add_argument("--audit-samples", type=int, default=180)
    parser.add_argument("--label-review-samples", type=int, default=120, help="Top suspicious labeled samples to copy for manual review.")
    parser.add_argument("--tiny-box-threshold", type=float, default=0.001, help="Boxes smaller than this normalized area are flagged.")
    parser.add_argument("--edge-margin", type=float, default=0.01, help="Boxes touching this normalized margin are flagged.")
    parser.add_argument("--elongated-ratio", type=float, default=8.0, help="Boxes above this aspect ratio are flagged.")
    parser.add_argument("--duplicate-iou", type=float, default=0.9, help="Same-class boxes above this IoU are flagged as duplicates.")
    parser.add_argument("--no-copy-audit-samples", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ratios = {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio}
    ratio_sum = sum(ratios.values())
    if ratio_sum <= 0:
        raise ValueError("划分比例总和必须大于 0")
    ratios = {k: v / ratio_sum for k, v in ratios.items()}

    data_config_path = Path(args.data_config).resolve()
    config = resolve_dataset_config(data_config_path)
    class_names = config["names"]
    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    all_records: List[Record] = []
    existing_split_records: Dict[str, List[Record]] = {}
    for split in SPLITS:
        image_dir = Path(config[split]).resolve()
        records = load_records(split=split, image_dir=image_dir)
        existing_split_records[split] = records
        all_records.extend(records)

    split_records = stratified_split(
        records=all_records,
        num_classes=len(class_names),
        ratios=ratios,
        seed=args.seed,
    )

    if args.dry_run:
        print("[DRY-RUN] 分层划分统计:")
        for split in SPLITS:
            img_counts, box_counts = count_distribution(split_records[split], len(class_names))
            print(f"  [{split}] images={len(split_records[split])}")
            for cid, cname in enumerate(class_names):
                print(f"    {cname:<16} images={img_counts[cid]:>4} boxes={box_counts[cid]:>4}")
        return

    output_root = Path(args.output_root).resolve()
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    output_map = export_base_dataset(split_records=split_records, output_root=output_root)

    oversample_names = parse_class_names(args.oversample_classes)
    oversample_ids = [class_to_id[name] for name in oversample_names if name in class_to_id]
    oversample_added = oversample_classes(
        output_map=output_map,
        target_class_ids=oversample_ids,
        class_names=class_names,
        factor=args.oversample_factor,
        seed=args.seed,
    )

    generated_background_added = 0
    generated_background_dir = Path(args.generated_background_dir).resolve()
    if args.generate_background_pool:
        if generated_background_dir.exists():
            shutil.rmtree(generated_background_dir)
        generated_background_added = generate_background_pool_from_dataset(
            records=split_records["train"],
            output_dir=generated_background_dir,
            max_samples=args.generated_background_max_samples,
            patch_size=args.generated_background_patch_size,
            min_image_side=args.generated_background_min_side,
            attempts_per_image=args.generated_background_attempts,
            seed=args.seed,
        )

    background_source = Path(args.background_source).resolve() if args.background_source else None
    if background_source is None and generated_background_added > 0:
        background_source = generated_background_dir
    background_added = add_background_images(
        output_map=output_map,
        background_source=background_source,
        ratio=args.background_ratio,
        seed=args.seed,
    )

    hard_negative_source = Path(args.hard_negative_source).resolve() if args.hard_negative_source else None
    hard_negative_model = Path(args.hard_negative_model).resolve() if args.hard_negative_model else None
    hard_negative_added, hard_negative_csv = mine_hard_negatives(
        output_root=output_root,
        output_map=output_map,
        hard_negative_source=hard_negative_source,
        model_path=hard_negative_model,
        class_names=class_names,
        conf=args.hard_negative_conf,
        iou=args.hard_negative_iou,
        imgsz=args.hard_negative_imgsz,
        max_samples=args.hard_negative_max_samples,
        device=args.hard_negative_device,
    )

    audit_names = parse_class_names(args.audit_classes)
    audit_ids = {class_to_id[name] for name in audit_names if name in class_to_id}
    audit_csv = write_audit_sample(
        output_root=output_root,
        records_by_split=output_map,
        audit_class_ids=audit_ids,
        class_names=class_names,
        sample_size=args.audit_samples,
        seed=args.seed,
        copy_files=not args.no_copy_audit_samples,
    )
    label_review_csv = write_label_review_candidates(
        output_root=output_root,
        records_by_split=output_map,
        focus_class_ids=audit_ids,
        class_names=class_names,
        tiny_box_threshold=args.tiny_box_threshold,
        edge_margin=args.edge_margin,
        elongated_ratio=args.elongated_ratio,
        duplicate_iou=args.duplicate_iou,
        sample_size=args.label_review_samples,
        copy_files=not args.no_copy_audit_samples,
    )

    dataset_yaml = write_dataset_yaml(output_root=output_root, class_names=class_names)
    write_distribution_report(
        report_path=output_root / "reports" / "distribution_prepared.csv",
        title="prepared",
        records_by_split=output_map,
        class_names=class_names,
    )

    print("=" * 70)
    print("Dataset preparation complete")
    print(f"Output root: {output_root}")
    print(f"Dataset YAML: {dataset_yaml}")
    print(f"Audit sample CSV: {audit_csv}")
    print(f"Label review CSV: {label_review_csv}")
    print(f"Oversample added: {oversample_added}")
    print(f"Generated pseudo backgrounds: {generated_background_added}")
    print(f"Background added: {background_added}")
    print(f"Hard negatives added: {hard_negative_added}")
    if hard_negative_csv is not None:
        print(f"Hard negative CSV: {hard_negative_csv}")
    print("=" * 70)
    for split in SPLITS:
        records = output_map[split]
        img_counts = [0] * len(class_names)
        for rec in records:
            for c in rec.classes:
                img_counts[c] += 1
        print(f"[{split}] images={len(records)}")
        for cid, cname in enumerate(class_names):
            print(f"  {cname:<16} images={img_counts[cid]:>5}")


if __name__ == "__main__":
    main()
