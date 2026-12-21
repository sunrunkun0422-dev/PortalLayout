"""Run frozen PortalLayout on the released 160 Stanford panorama pairs."""
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict", "fit"])
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    if args.device == "cuda":
        import torch
        torch.cuda.init()
    from portallayout.evaluation.stanford_portal import run
    run(args.stage, args.device, args.workers)
