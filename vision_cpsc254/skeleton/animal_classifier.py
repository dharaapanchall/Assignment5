#!/usr/bin/env python3
"""
skeleton_animal_classifier.py

Skeleton version of animal_classifier.py for assignments.
Keep function names/signatures intact. Replace core implementations with TODOs
so students implement the missing pieces.
"""

import os
import time
import argparse
import re
import json
from pathlib import Path
from collections import defaultdict

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision

# fallback fuzzy matcher
import difflib
from urllib import request as urllib_request

# Small utility: try to import Levenshtein (optional)
try:
    import Levenshtein  # type: ignore
    _have_lev = True
except Exception:
    _have_lev = False


def normalize_text(s: str) -> str:
    """
    Normalize a text string for comparisons: lower-case, remove non-alphanumeric,
    collapse whitespace and trim.
    """
    s = s.lower()
    s = re.sub(r'[^0-9a-z]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def fuzzy_similarity(a: str, b: str) -> float:
    """
    Return a normalized similarity score (0..1) between two strings.
    Uses python-Levenshtein if available, otherwise fallback to difflib.
    """
    if _have_lev:
        return Levenshtein.ratio(a, b)
    else:
        return difflib.SequenceMatcher(None, a, b).ratio()


def list_image_files(folder: Path):
    """
    Return a sorted list of image files in a folder (by filename).
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in exts and p.is_file()])


def simple_singular(word: str) -> str:
    """
    Very naive singularization helper for simple plural forms.
    """
    if word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith('sses') or word.endswith('shes') or word.endswith('ches'):
        return word[:-2]
    if word.endswith('es') and len(word) > 3:
        return word[:-2]
    if word.endswith('s') and len(word) > 2:
        return word[:-1]
    return word


def load_imagenet_labels_from_torch(weights_enum):
    labels = weights_enum.meta.get('categories', []) if weights_enum else []
    return list(labels) if len(labels) == 1000 else None


def download_imagenet_labels():
    try:
        with urllib_request.urlopen('https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt', timeout=15) as response:
            labels = response.read().decode('utf-8').splitlines()
        return labels if len(labels) == 1000 else None
    except Exception:
        return None


def load_imagenet_labels(model_name="resnet50"):
    weights = torchvision.models.get_model_weights(model_name).DEFAULT
    return load_imagenet_labels_from_torch(weights) or download_imagenet_labels()


def load_pretrained_resnet(name="resnet50", device="cpu"):
    if name not in ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152'):
        raise ValueError(f'Unsupported ResNet variant: {name}')
    weights = torchvision.models.get_model_weights(name).DEFAULT
    model = getattr(torchvision.models, name)(weights=weights).to(device)
    model.eval()
    return model, weights.transforms(), weights


def model_summary(model: nn.Module):
    conv = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    return {
        'total_params': sum(p.numel() for p in model.parameters()),
        'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'conv_layers_count': len(conv),
        'conv_out_channels': [m.out_channels for m in conv],
        'batchnorm_count': sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()),
        'linear_layers_count': sum(isinstance(m, nn.Linear) for m in model.modules()),
        'layers_with_params_count': sum(any(True for _ in m.parameters(recurse=False)) for m in model.modules()),
        'top_level_modules': [type(m).__name__ for m in model.children()],
    }


def print_model_info(name: str, summary: dict, labels):
    """
    Nicely print model information and label availability.
    """
    print("="*80)
    print(f"Model: {name}")
    print(f"Nominal architecture depth: {name.replace('resnet', '')} layers")
    for key in ('conv_layers_count', 'conv_out_channels', 'batchnorm_count', 'linear_layers_count', 'layers_with_params_count'):
        print(f"{key}: {summary[key]}")
    print("Architecture: residual skip connections, batch normalization, ReLU, max pooling, adaptive average pooling, fully connected classifier")
    print("Convolution count includes projection shortcuts; nominal depth does not.")
    print(f"Top-level modules: {summary.get('top_level_modules')}")
    print(f"Total parameters: {summary.get('total_params'):,}")
    print(f"Trainable parameters: {summary.get('trainable_params'):,}")
    if labels is not None:
        print(f"ImageNet label count available: {len(labels)}")
    else:
        print("No ImageNet label metadata available locally and download failed; predictions will be class indices.")
    print("="*80)


def resolve_label_strings_to_indices(labels_list, request):
    """
    Resolve a user-requested label (string or integer) to ImageNet indices using the provided labels_list.
    Returns a list of indices (possibly empty).
    """
    if labels_list is None:
        return []
    out = []
    if isinstance(request, int):
        if 0 <= request < len(labels_list):
            out.append(request)
        return out
    req_norm = normalize_text(str(request))
    for i, lab in enumerate(labels_list):
        lab_norm = normalize_text(lab)
        if lab_norm == req_norm:
            out.append(i)
    # substring fallback
    if not out:
        for i, lab in enumerate(labels_list):
            lab_norm = normalize_text(lab)
            if req_norm in lab_norm or lab_norm in req_norm:
                out.append(i)
    return out


def build_mapping_from_folders_to_imagenet(folder_names, imagenet_labels, fuzzy_threshold=0.65, verbose=False):
    """Map broad dataset categories to valid ImageNet species/breeds.
    Unrepresented categories remain unmapped rather than counting unrelated animals.
    """
    labels = imagenet_labels or []
    aliases = {
        'antelope': ['hartebeest', 'impala', 'gazelle'],
        'bear': ['brown bear', 'American black bear', 'ice bear', 'sloth bear'],
        'bee': ['bee'], 'beetle': ['tiger beetle', 'ground beetle', 'long-horned beetle', 'leaf beetle', 'dung beetle', 'rhinoceros beetle', 'weevil', 'ladybug'],
        'boar': ['wild boar', 'warthog'], 'butterfly': ['admiral', 'ringlet', 'monarch', 'cabbage butterfly', 'sulphur butterfly', 'lycaenid'],
        'cat': ['tabby', 'tiger cat', 'Persian cat', 'Siamese cat', 'Egyptian cat'],
        'cow': ['ox'], 'crab': ['Dungeness crab', 'rock crab', 'fiddler crab', 'king crab'],
        'deer': [], 'duck': ['drake', 'red-breasted merganser'], 'eagle': ['bald eagle'],
        'elephant': ['Indian elephant', 'African elephant', 'tusker'],
        'fox': ['red fox', 'kit fox', 'Arctic fox', 'grey fox'], 'hare': ['hare'],
        'lizard': ['banded gecko', 'common iguana', 'American chameleon', 'whiptail', 'agama', 'frilled lizard', 'alligator lizard', 'Gila monster', 'green lizard', 'African chameleon', 'Komodo dragon'],
        'lobster': ['American lobster', 'spiny lobster'], 'mouse': ['mouse'],
        'owl': ['great grey owl'], 'panda': ['giant panda', 'lesser panda'],
        'parrot': ['African grey', 'macaw', 'sulphur-crested cockatoo', 'lorikeet'],
        'pelecaniformes': ['pelican', 'bittern', 'American egret', 'little blue heron'],
        'penguin': ['king penguin'], 'pig': ['hog'], 'possum': ['opossum'],
        'sandpiper': ['red-backed sandpiper'], 'seal': [],
        'shark': ['great white shark', 'tiger shark', 'hammerhead'],
        'sheep': ['ram', 'bighorn'], 'sparrow': ['house finch'],
        'squirrel': ['fox squirrel'], 'starfish': ['starfish'],
        'swan': ['black swan'], 'tiger': ['tiger'],
        'turtle': ['loggerhead', 'leatherback turtle', 'mud turtle', 'terrapin', 'box turtle'],
        'whale': ['grey whale', 'killer whale'], 'wolf': ['timber wolf', 'white wolf', 'red wolf'],
        'woodpecker': [], 'horse': ['sorrel'], 'goat': ['ibex'],
    }
    # House finches are not sparrows; do not accept them as matches.
    aliases['sparrow'] = []
    mapping = {}
    normalized = [normalize_text(x) for x in labels]
    for folder in folder_names:
        f = normalize_text(folder)
        allowed = {normalize_text(x) for x in aliases.get(f, [f])}
        if f in aliases and aliases[f]:
            allowed.add(f)
        indices = {i for i, label in enumerate(normalized) if label in allowed}
        # Standard ImageNet-1K contiguous groups (dog breeds and snake species).
        if len(labels) == 1000 and f == 'dog':
            indices.update(range(151, 269))
        if len(labels) == 1000 and f == 'snake':
            indices.update(range(52, 69))
        if f == 'caterpillar':
            indices.update(i for i, x in enumerate(normalized) if x == 'caterpillar')
        mapping[folder] = indices
        if verbose:
            print(f"Mapping for {folder}: {[labels[i] for i in sorted(indices)]}")
    return mapping


def predict_image(model, preprocess, image_path: Path, device='cpu'):
    """
    Run a forward pass on the given image and return (pred_idx, prob).
    Students should ensure preprocessing matches the model's expected transforms.
    """
    # Convert to RGB and apply the pretrained weights preprocessing.
    with Image.open(image_path) as source:
        img = source.convert("RGB")
    inp = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(inp)
        probs = torch.nn.functional.softmax(out, dim=1)
        top_prob, top_idx = torch.topk(probs, k=1, dim=1)
    return int(top_idx[0,0].item()), float(top_prob[0,0].item())


def main(args):
    """
    Main orchestration: load model, labels, build mapping, run predictions over dataset,
    compute and print accuracy, and save the model state_dict.
    NOTE: The final save step is left as a TODO so students implement saving using torch.save.
    """
    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory {data_dir} does not exist")

    device = 'cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu'
    print(f"Using device: {device}")

    # Load pretrained model and matching transforms
    model, preprocess, weights = load_pretrained_resnet(args.model, device=device)
    imagenet_labels = load_imagenet_labels(args.model)
    if imagenet_labels is None:
        print("Warning: Could not obtain ImageNet labels. Provide --label-map to map folders to indices or enable internet so labels can be downloaded.")
    summary = model_summary(model)
    print_model_info(args.model, summary, imagenet_labels)

    print("Unmapped classes will count as incorrect unless the label exactly matches.")
    # gather classes
    class_folders = [p for p in sorted(data_dir.iterdir()) if p.is_dir()]
    if not class_folders:
        raise RuntimeError(f"No subfolders found in {data_dir}. Each class should be in its own folder with images.")
    folder_names = [p.name for p in class_folders]

    # Load optional user-provided mapping file (JSON)
    user_map = {}
    if args.label_map:
        lm_path = Path(args.label_map)
        if not lm_path.exists():
            raise FileNotFoundError(f"Label map file {lm_path} not found")
        with open(lm_path, "r", encoding="utf-8") as f:
            user_map = json.load(f)
        print(f"Loaded user label map with {len(user_map)} entries (will try to resolve strings -> indices).")

    # Resolve user_map to indices if possible (safely, minimal skeleton)
    user_map_indices = {}
    if user_map:
        for k, v in user_map.items():
            indices = set()
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, int):
                        indices.add(item)
                    else:
                        if imagenet_labels:
                            resolved = resolve_label_strings_to_indices(imagenet_labels, item)
                            indices.update(resolved)
                user_map_indices[k] = indices
            else:
                if isinstance(v, int):
                    user_map_indices[k] = {v}
                else:
                    if imagenet_labels:
                        user_map_indices[k] = set(resolve_label_strings_to_indices(imagenet_labels, v))

    # Build automated mapping for all folders (minimal skeleton behavior)
    auto_map = {}
    if imagenet_labels:
        auto_map = build_mapping_from_folders_to_imagenet(folder_names, imagenet_labels, fuzzy_threshold=args.fuzzy_threshold, verbose=args.verbose)

    # final mapping: prioritize user_map_indices, otherwise auto_map
    final_map = {}
    for f in folder_names:
        if f in user_map_indices and user_map_indices[f]:
            final_map[f] = user_map_indices[f]
        else:
            final_map[f] = auto_map.get(f, set())

    # print mapping summary (minimal)
    print("="*80)
    print("Folder -> mapped ImageNet label indices summary (showing up to 6 indices, and sample labels if available):")
    for f in folder_names:
        idxs = sorted(list(final_map.get(f, set())))
        sample_labels = [imagenet_labels[i] for i in idxs[:6]] if imagenet_labels and idxs else []
        print(f"  {f} : {len(idxs)} indices -> {idxs[:6]}  labels_sample={sample_labels}")
    print("="*80)

    # collect all (image_path, true_label) pairs
    items = []
    per_class_counts = {}
    for cf in class_folders:
        imgs = list_image_files(cf)
        for im in imgs:
            items.append((im, cf.name))
        per_class_counts[cf.name] = len(imgs)
    total_images = len(items)
    if total_images == 0:
        raise RuntimeError("Found 0 images in dataset. Check that images are .jpg/.png etc.")

    print(f"Found {len(folder_names)} classes and {total_images} images.")
    print("Beginning classification...")

    correct = 0
    per_class_correct = defaultdict(int)
    t_start = time.time()

    for img_path, true_label in tqdm(items, desc="Classifying", unit="img"):
        pred_idx, prob = predict_image(model, preprocess, img_path, device=device)
        pred_label = imagenet_labels[pred_idx] if imagenet_labels and 0 <= pred_idx < len(imagenet_labels) else str(pred_idx)

        mapped_indices = final_map.get(true_label, set())

        matched = False
        reason = ""
        # Evaluate using the semantic mapping, not arbitrary string similarity.
        if mapped_indices:
            if pred_idx in mapped_indices:
                matched = True
                reason = "mapped-index-match"
            else:
                matched = False
                reason = "mapped-miss"
        else:
            # no mapping: naive text comparison
            norm_true = normalize_text(true_label)
            norm_pred = normalize_text(pred_label)
            if norm_true == norm_pred:
                matched = True
                reason = "no-map-text-match"
            else:
                matched = False
                reason = "no-map-miss"

        if matched:
            correct += 1
            per_class_correct[true_label] += 1

        if args.verbose:
            print(f"{img_path.name} -> pred_idx={pred_idx} pred_label='{pred_label}' p={prob:.3f} | true='{true_label}' | matched={matched} ({reason})")

    t_end = time.time()
    total_time = t_end - t_start
    accuracy = correct / total_images * 100.0

    print("\n" + "="*80)
    print(f"Total images classified : {total_images}")
    print(f"Correct predictions      : {correct}")
    print(f"Overall accuracy         : {accuracy:.2f}%")
    print(f"Total classification time: {total_time:.2f} seconds")
    print(f"Avg time / image         : {total_time/total_images:.4f} seconds")
    print("="*80)
    print("Per-class summary (class : correct / total -> accuracy):")
    for cls in sorted(per_class_counts.keys()):
        c = per_class_correct.get(cls, 0)
        tot = per_class_counts[cls]
        acc = (c / tot * 100.0) if tot>0 else 0.0
        print(f"  {cls} : {c} / {tot} -> {acc:.2f}%")
    print("="*80)
    if imagenet_labels is None:
        print("Warning: ImageNet label strings unavailable (download failed). Provide --label-map or enable internet.")
    print("Done.")

    torch.save(model.state_dict(), "animal_classifier.pth")
    print("Saved animal_classifier.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify images in folder structure using pretrained ResNet (ImageNet weights). Improved mapping to ImageNet labels.")
    parser.add_argument("--data-dir", type=str, default="../datasets/animals", help="Path to dataset root (folders of classes)")
    parser.add_argument("--model", type=str, default="resnet50", help="ResNet variant: resnet18, resnet34, resnet50, resnet101, resnet152")
    parser.add_argument("--fuzzy-threshold", type=float, default=0.65, help="Fuzzy match threshold (0-1) for mapping and fallback matching.")
    parser.add_argument("--label-map", type=str, default="", help="Optional JSON file mapping folder names to ImageNet labels/indices.")
    parser.add_argument("--verbose", action="store_true", help="Print each prediction (verbose).")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU even if CUDA available.")
    args = parser.parse_args()
    main(args)