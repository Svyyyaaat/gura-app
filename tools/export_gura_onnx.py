import sys, torch, os
sys.path.insert(0, "/tmp/RVC")
from infer.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM

def export_onnx(ModelPath, ExportedPath):
    cpt = torch.load(ModelPath, map_location="cpu")
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    vec_channels = 256 if cpt.get("version", "v1") == "v1" else 768
    test_phone = torch.rand(1, 200, vec_channels)
    test_phone_lengths = torch.tensor([200]).long()
    test_pitch = torch.randint(size=(1, 200), low=5, high=255)
    test_pitchf = torch.rand(1, 200)
    test_ds = torch.LongTensor([0])
    test_rnd = torch.rand(1, 192, 200)
    net_g = SynthesizerTrnMsNSFsidM(*cpt["config"], is_half=False, version=cpt.get("version","v1"))
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    input_names = ["phone","phone_lengths","pitch","pitchf","ds","rnd"]
    torch.onnx.export(
        net_g,
        (test_phone, test_phone_lengths, test_pitch, test_pitchf, test_ds, test_rnd),
        ExportedPath,
        dynamic_axes={"phone":[1],"pitch":[1],"pitchf":[1],"rnd":[2]},
        do_constant_folding=False, opset_version=17, verbose=False,
        input_names=input_names, output_names=["audio"], dynamo=False,
    )
    try:
        import onnxsim, onnx
        m,_ = onnxsim.simplify(ExportedPath); onnx.save(m, ExportedPath)
        print("simplified OK")
    except Exception as e:
        print("skip simplify:", e)
    print("model sr:", cpt["sr"], "f0:", cpt["f0"], "version:", cpt.get("version"))
    print("Exported ->", ExportedPath, os.path.getsize(ExportedPath), "bytes")

export_onnx("/tmp/GuraTalkV2.pth", "/tmp/assets/gura_talk_v2.onnx")
