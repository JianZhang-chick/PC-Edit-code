"""Run PC-Edit on the bundled examples or on your own image."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops
from pcedit.pipeline import Editor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", nargs="+", metavar="NAME", help="One or more folders under example/")
    group.add_argument("--image", type=Path, help="Source image for a custom edit")
    parser.add_argument("--source-prompt")
    parser.add_argument("--target-prompt")
    parser.add_argument("--task", choices=["addition", "replacement"])
    parser.add_argument("--output", type=Path, help="Output PNG for a custom edit")
    parser.add_argument("--output-dir", type=Path, help="Example outputs (default: outputs/)")
    parser.add_argument("--model-dir", type=Path, help="Optional local FLUX.1-dev repository")
    parser.add_argument("--safety-model", default="Falconsai/nsfw_image_detection",
                        help="Hugging Face model ID or local classifier directory")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    jobs = []
    if args.example:
        if any((args.image, args.output, args.source_prompt, args.target_prompt, args.task)):
            parser.error("Use --output-dir for examples. Input prompts and task come from edit.json.")
        examples = Path(__file__).resolve().parent / "example"
        choices = {p.parent.name: p.parent for p in examples.glob("*/edit.json")}
        for name in args.example:
            if name not in choices:
                parser.error(f"Available examples: {', '.join(sorted(choices))}")
            case = choices[name]
            settings = json.loads((case / "edit.json").read_text(encoding="utf-8"))
            jobs.append((case / "source.png", settings, (args.output_dir or Path("outputs")) / f"{name}.png",
                         case / "reference.png"))
    else:
        if not args.source_prompt or not args.target_prompt or not args.task or not args.output or args.output_dir:
            parser.error("Custom edits require --source-prompt, --target-prompt, --task and --output.")
        jobs.append((args.image, dict(source_prompt=args.source_prompt, target_prompt=args.target_prompt,
                                     task=args.task), args.output, None))
    for image_path, _, output, reference in jobs:
        if not image_path.is_file() or output.suffix.lower() != ".png":
            parser.error(f"Expected a source image and a .png output: {image_path}, {output}")
        if output.resolve() in {p.resolve() for p in (image_path, reference) if p is not None}:
            parser.error("Choose an output path separate from the source and reference.")
    editor = Editor(args.model_dir, args.safety_model, args.device)
    for image_path, settings, output, reference in jobs:
        with Image.open(image_path) as source:
            result = editor.edit(source, **settings)
        output.parent.mkdir(exist_ok=True, parents=True)
        result.save(output)
        print(f"Saved {output}", flush=True)
        if reference is not None:
            with Image.open(reference) as expected:
                same = result.size == expected.size and ImageChops.difference(result, expected.convert("RGB")).getbbox() is None
            print(f"Reference RGB pixels: {'identical' if same else 'different'}", flush=True)


if __name__ == "__main__":
    main()
