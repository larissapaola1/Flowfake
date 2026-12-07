"""Run one reconstruction method on a prepared set of matched triplets."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("real", "sd35", "flux")
METHODS = ("vae", "one-step", "ode")
SCORE_COLUMNS = ("image_id", "source", "mae", "seconds")


def integrate_euler(latent, sigmas, velocity):
    for start, end in zip(sigmas, sigmas[1:]):
        latent = latent + (end - start) * velocity(latent, start)
    return latent


def one_step(clean, sigma, seed, velocity):
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(clean.device)
    noisy = torch.lerp(clean, noise, sigma)
    return noisy - sigma * velocity(noisy, sigma)


class Reconstructor:
    def __init__(self, model, vae, pipeline, device, offload):
        self.model = model
        self.vae = vae
        self.pipeline = pipeline
        self.device = device
        self.offload = offload

    def schedule(self, size, steps):
        pipe = self.pipeline
        height, width = (dimension // pipe.vae_scale_factor for dimension in size)
        config = pipe.scheduler.config
        kwargs = {}
        if self.model == "flux" and not config.get("use_flow_sigmas", False):
            kwargs["sigmas"] = np.linspace(1.0, 1.0 / steps, steps)
        if config.get("use_dynamic_shifting", False):
            patch_size = 2 if self.model == "flux" else pipe.transformer.config.patch_size
            tokens = (height // patch_size) * (width // patch_size)
            base = config.get("base_shift", 0.5)
            maximum = config.get("max_shift", 1.15 if self.model == "flux" else 1.16)
            lower = config.get("base_image_seq_len", 256)
            upper = config.get("max_image_seq_len", 4096)
            kwargs["mu"] = base + (maximum - base) * (tokens - lower) / (upper - lower)
        pipe.scheduler.set_timesteps(steps, **kwargs)
        sigmas = pipe.scheduler.sigmas.cpu().tolist()
        if len(sigmas) != steps + 1 or sigmas[-1] != 0 or any(
            left <= right for left, right in zip(sigmas, sigmas[1:])
        ):
            raise ValueError(f"Expected descending flow sigmas ending at zero, got {sigmas}")
        return sigmas

    def velocity(self, prompt, clean, guidance):
        if self.model == "flux":
            return self.flux_velocity(prompt, clean, guidance)
        return self.sd35_velocity(prompt, guidance)

    def flux_velocity(self, prompt, clean, guidance):
        pipe = self.pipeline
        dtype = pipe.transformer.dtype
        embeddings, pooled, text_ids = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, device=self.device, max_sequence_length=512,
        )
        batch, channels, height, width = clean.shape
        image_ids = pipe._prepare_latent_image_ids(
            batch, height // 2, width // 2, self.device, dtype
        )
        image_height, image_width = (height * pipe.vae_scale_factor, width * pipe.vae_scale_factor)
        guidance_tensor = None
        if pipe.transformer.config.guidance_embeds:
            guidance_tensor = torch.full((batch,), guidance, device=self.device, dtype=torch.float32)

        def predict(latent, sigma):
            packed = pipe._pack_latents(latent.to(dtype), batch, channels, height, width)
            prediction = pipe.transformer(
                hidden_states=packed,
                timestep=torch.full((batch,), sigma, device=self.device, dtype=dtype),
                guidance=guidance_tensor,
                encoder_hidden_states=embeddings,
                pooled_projections=pooled,
                txt_ids=text_ids,
                img_ids=image_ids,
                return_dict=False,
            )[0]
            return pipe._unpack_latents(
                prediction, image_height, image_width, pipe.vae_scale_factor
            ).float()

        return predict

    def sd35_velocity(self, prompt, guidance):
        pipe = self.pipeline
        dtype = pipe.transformer.dtype
        use_cfg = guidance > 1
        positive, negative, pooled, negative_pooled = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None, device=self.device,
            do_classifier_free_guidance=use_cfg,
            negative_prompt="", max_sequence_length=256,
        )
        if use_cfg:
            positive = torch.cat((negative, positive))
            pooled = torch.cat((negative_pooled, pooled))

        def predict(latent, sigma):
            model_input = torch.cat((latent, latent)) if use_cfg else latent
            prediction = pipe.transformer(
                hidden_states=model_input.to(dtype),
                timestep=torch.full((len(model_input),), 1000 * sigma, device=self.device),
                encoder_hidden_states=positive,
                pooled_projections=pooled,
                return_dict=False,
            )[0].float()
            if use_cfg:
                unconditional, conditional = prediction.chunk(2)
                return unconditional + guidance * (conditional - unconditional)
            return prediction

        return predict

    @torch.inference_mode()
    def reconstruct(self, pixels, prompt, method, settings, image_id):
        image = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
        image = image.to(self.device, dtype=torch.float32) / 127.5 - 1
        latent = self.vae.encode(image).latent_dist.mode().float()
        if method != "vae":
            scale = self.vae.config.scaling_factor
            shift = self.vae.config.get("shift_factor") or 0.0
            clean = (latent - shift) * scale
            velocity = self.velocity(prompt, clean, settings["guidance"])
            if method == "one-step":
                latent = one_step(clean, settings["sigma"], settings["seed"] + image_id, velocity)
            else:
                sigmas = settings["sigmas"]
                noisy = integrate_euler(clean, sigmas[::-1], velocity)
                latent = integrate_euler(noisy, sigmas, velocity)
            latent = latent / scale + shift
        restored = (self.vae.decode(latent).sample[0].float() / 2 + 0.5).clamp(0, 1)
        restored = restored.permute(1, 2, 0).cpu().numpy()
        if self.offload:
            self.pipeline.maybe_free_model_hooks()
        return restored


def load_model(args, device, dtype, weights):
    from diffusers import AutoencoderKL, FluxPipeline, StableDiffusion3Pipeline

    options = {"local_files_only": args.offline, "revision": args.revision, "use_safetensors": True}
    if args.method == "vae":
        subfolder = None if (Path(weights) / "config.json").is_file() else "vae"
        vae = AutoencoderKL.from_pretrained(
            weights, subfolder=subfolder, torch_dtype=torch.float32, **options
        ).to(device)
        return Reconstructor(args.model, vae, None, device, False)

    cls = FluxPipeline if args.model == "flux" else StableDiffusion3Pipeline
    pipeline = cls.from_pretrained(weights, torch_dtype=dtype, **options)
    pipeline.vae.to(dtype=torch.float32)
    if args.cpu_offload:
        pipeline.enable_model_cpu_offload(device=device)
    else:
        pipeline.to(device)
    return Reconstructor(args.model, pipeline.vae, pipeline, device, args.cpu_offload)


def save_scores(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(args, reference=None):
    config = yaml.safe_load((ROOT / "base.yaml").read_text())
    model_config = config["models"][args.model]
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    size = manifest["preprocessing"]["size"]
    cohort = manifest["samples"][:args.limit]
    if not cohort:
        raise ValueError("The prepared manifest contains no triplets.")
    sources = tuple(manifest.get("sources", SOURCES))
    if len(sources) < 2 or sources[0] != "real" or len(set(sources)) != len(sources):
        raise ValueError("Manifest sources must start with real and include distinct generators.")
    if "sources" in manifest and any(set(sample["images"]) != set(sources) for sample in cohort):
        raise ValueError("Each sample must have one image per manifest source.")
    weights = reference["weights"] if reference else (
        str(args.weights.expanduser().resolve()) if args.weights else model_config["id"]
    )
    device_name = args.device
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Check the GPU allocation and installed PyTorch build.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Metal is unavailable in this Python session. Try --device cpu for the VAE.")
    if args.cpu_offload and (device.type != "cuda" or args.method == "vae"):
        raise ValueError("--cpu-offload is for the full models on CUDA.")
    dtype = (
        torch.float32 if device.type == "cpu" or args.method == "vae" else
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else
        torch.float16
    )
    settings = {
        "model": args.model,
        "method": args.method,
        "weights": weights,
        "revision": args.revision,
        "device": device_name,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else device_name,
        "dtype": str(dtype),
        "vae_dtype": "torch.float32",
        "posterior": "mode",
        "cpu_offload": args.cpu_offload,
        "torch_version": str(torch.__version__),
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "image_ids": [sample["image_id"] for sample in cohort],
        "guidance": (args.guidance if args.guidance is not None else model_config["cfg"])
        if args.method != "vae" else None,
        "prompt": "shared COCO caption" if args.method != "vae" else None,
        "sigma": args.sigma if args.method == "one-step" else None,
        "seed": (reference["seed"] if reference else config["seed"])
        if args.method == "one-step" else None,
        "noise_seed_rule": "seed + COCO image ID" if args.method == "one-step" else None,
        "solver": "explicit Euler, both directions" if args.method == "ode" else None,
        "steps_per_direction": args.steps if args.method == "ode" else None,
        "save_images": args.save_images,
    }
    if sources != SOURCES:
        settings["sources"] = list(sources)
        if args.method != "vae":
            settings["prompt"] = "shared scene prompt"
        if args.method == "one-step":
            settings["noise_seed_rule"] = "seed + scene ID"
    if reference:
        for key in ("dtype", "vae_dtype", "posterior", "guidance", "sigma", "seed",
                    "cpu_offload", "solver", "steps_per_direction"):
            if settings[key] != reference[key]:
                raise ValueError(f"Reconstruction setting {key} differs from the reference run.")
        settings["reference_manifest_sha256"] = reference["manifest_sha256"]

    output = args.output / args.model / args.method
    output.mkdir(parents=True, exist_ok=True)
    # Slurm runs use one job per model and method. The lock also protects manual resumes.
    import fcntl
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_condition(args, output, device, dtype, weights, settings, size, cohort, sources, reference)


def run_condition(args, output, device, dtype, weights, settings, size, cohort, sources, reference):
    from diffusers import __version__ as diffusers_version
    from transformers import __version__ as transformers_version

    settings["diffusers_version"] = diffusers_version
    settings["transformers_version"] = transformers_version
    settings_path = output / "settings.json"
    saved = json.loads(settings_path.read_text()) if settings_path.exists() else None
    if saved is not None and {k: v for k, v in saved.items() if k != "sigmas"} != settings:
        raise ValueError(f"Settings changed for {output}. Choose a new --output directory.")

    scores_path = output / "scores.csv"
    rows = []
    if scores_path.exists():
        with scores_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    done = {(int(row["image_id"]), row["source"]) for row in rows}
    expected = {(image_id, source) for image_id in settings["image_ids"] for source in sources}
    if not done <= expected or len(done) != len(rows):
        raise ValueError(f"Unexpected or duplicate rows in {scores_path}")
    if done == expected:
        print(f"Already complete: {scores_path}")
        return

    engine = load_model(args, device, dtype, weights)
    if args.method == "ode":
        settings["sigmas"] = engine.schedule(size, args.steps)
        if reference and reference["sigmas"] != settings["sigmas"]:
            raise ValueError("ODE schedule differs from the reference run.")
        if saved is not None and settings["sigmas"] != saved["sigmas"]:
            raise ValueError(f"Scheduler changed for {output}. Choose a new --output directory.")
    temporary_settings = settings_path.with_suffix(".tmp")
    temporary_settings.write_text(json.dumps(settings, indent=2) + "\n")
    temporary_settings.replace(settings_path)

    for index, sample in enumerate(cohort, 1):
        image_id = sample["image_id"]
        for source in sources:
            if (image_id, source) in done:
                continue
            path = args.manifest.parent / sample["images"][source]
            with Image.open(path) as image:
                if image.mode != "RGB" or list(image.size) != size:
                    raise ValueError(f"Unexpected image mode or dimensions: {path}")
                pixels = np.array(image, copy=True)
            start = perf_counter()
            restored = engine.reconstruct(pixels, sample["caption"], args.method, settings, image_id)
            elapsed = perf_counter() - start
            mae = float(np.abs(pixels.astype(np.float32) / 255 - restored).mean())
            if not np.isfinite(mae):
                raise ValueError(f"Non-finite reconstruction error for {path}")
            if args.save_images:
                folder = output / "images" / source
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.rint(restored * 255).astype(np.uint8)).save(folder / path.name)
            rows.append({"image_id": image_id, "source": source, "mae": mae, "seconds": elapsed})
        save_scores(scores_path, rows)
        print(f"{args.model}/{args.method}: {index}/{len(cohort)} triplets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SOURCES[1:])
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--settings-from", type=Path, help="Reuse a completed reference run's reconstruction settings")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "prepared" / "manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reconstruction" / "full")
    parser.add_argument("--weights", type=Path, help="Local Diffusers model or standalone VAE directory")
    parser.add_argument("--revision", help="Hugging Face model commit to load")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--cpu-offload", action="store_true", help="Move CUDA model components to GPU as needed")
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--sigma", type=float, default=0.5, help="Effective flow noise level for one-step")
    parser.add_argument("--steps", type=int, default=20, help="Euler steps per ODE direction")
    parser.add_argument("--limit", type=int, help="Use only the first N triplets")
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()
    reference = None
    if args.settings_from:
        reference = json.loads(args.settings_from.read_text())
        if reference["model"] not in SOURCES[1:] or reference["method"] not in METHODS:
            parser.error("The reference settings must specify a supported model and method.")
        for key in ("model", "method"):
            if getattr(args, key) not in (None, reference[key]):
                parser.error(f"--{key} disagrees with --settings-from.")
            setattr(args, key, reference[key])
        args.revision = reference["revision"]
        args.offline = args.offline or Path(reference["weights"]).is_absolute()
        args.guidance = reference["guidance"]
        args.sigma = reference["sigma"] if args.method == "one-step" else args.sigma
        args.steps = reference["steps_per_direction"] if args.method == "ode" else args.steps
        args.cpu_offload = reference["cpu_offload"]
    elif not args.model or not args.method:
        parser.error("Specify --model and --method, or use --settings-from.")
    if not 0 < args.sigma < 1 or args.steps < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use 0 < --sigma < 1 and positive --steps and --limit.")
    run(args, reference)


if __name__ == "__main__":
    main()
