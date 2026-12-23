import torch, collections, sys

sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
if not isinstance(sd, dict):
    print("checkpoint type:", type(sd).__name__)
    sys.exit(0)
keys = list(sd.keys())
print("keys:", len(keys))
print("first 6:", keys[:6])
print("last 3:", keys[-3:])
prefixes = collections.Counter(k.split(".")[0] for k in keys)
print("top prefixes:", prefixes.most_common(8))
total = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
print(f"total params: {total/1e6:.1f}M")
