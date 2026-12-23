import sys, torch
sys.path.insert(0, "/root/work/VALLR")
from transformers import VideoMAEConfig, Wav2Vec2Config
from Models.VALLR import VALLR

w2v = Wav2Vec2Config()
w2v.vocab_size = 40
m = VALLR(videomae_config=VideoMAEConfig(), wav2vec_config=w2v, adapter_dim=256)
m.eval()
sd = torch.load("/root/work/vallr/vallr_model.pth", map_location="cpu", weights_only=False)
if "state_dict" in sd:
    sd = sd["state_dict"]
missing, unexpected = m.load_state_dict(sd, strict=False)
print("missing:", len(missing), missing[:5])
print("unexpected:", len(unexpected), unexpected[:5])

x1 = torch.rand(1, 3, 16, 224, 224)   # (B,C,T,H,W)
x2 = torch.rand(1, 16, 3, 224, 224)   # (B,T,C,H,W)
for name, x in [("BCTHW", x1), ("BTCHW", x2)]:
    try:
        with torch.no_grad():
            logits, _ = m(x)
        print(name, "-> logits", tuple(logits.shape), "range", float(logits.min()), float(logits.max()))
    except Exception as e:
        print(name, "-> FAIL", str(e)[:120])
