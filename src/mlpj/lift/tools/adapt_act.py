"""从上游 ACT 创建 Lift 适配副本，拒绝覆盖已有目录。"""

import argparse
import shutil
from pathlib import Path

from mlpj.common.paths import PROJECT_ROOT


# ACT 的模型入口会从 detr/models 和 detr/util 导入这些文件。
MODEL_FILES = (
    "LICENSE",
    "detr/LICENSE",
    "detr/README.md",
    "detr/main.py",
    "detr/models/__init__.py",
    "detr/models/backbone.py",
    "detr/models/detr_vae.py",
    "detr/models/position_encoding.py",
    "detr/models/transformer.py",
    "detr/util/__init__.py",
    "detr/util/misc.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("third_party/lift/act_lift"),
                        help="新适配目录，默认使用随仓库提供的模型路径")
    args = parser.parse_args()
    source = PROJECT_ROOT / "third_party/lift/act"
    target = PROJECT_ROOT / args.output
    if target.exists() or target.is_symlink():
        raise SystemExit(f"{args.output} 已存在，停止以避免覆盖，请先检查。")
    for name in MODEL_FILES:
        if not (source / name).is_file():
            parser.error(f"缺少上游文件 {source / name}，普通训练无需运行适配工具")
    target.mkdir(parents=True, exist_ok=False)
    for name in MODEL_FILES:
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, dest)

    path = target / "detr/models/detr_vae.py"
    text = path.read_text()

    replacements = {
        "self.action_head = nn.Linear(hidden_dim, state_dim)": "self.action_head = nn.Linear(hidden_dim, 7)",
        "self.input_proj_robot_state = nn.Linear(14, hidden_dim)": "self.input_proj_robot_state = nn.Linear(9, hidden_dim)",
        "self.encoder_action_proj = nn.Linear(14, hidden_dim)": "self.encoder_action_proj = nn.Linear(7, hidden_dim)",
        "self.encoder_joint_proj = nn.Linear(14, hidden_dim)": "self.encoder_joint_proj = nn.Linear(9, hidden_dim)",
        "state_dim, num_queries, camera_names):": "state_dim, num_queries, camera_names, decoder_output_layer=0):",
        "self.num_queries = num_queries": "self.num_queries = num_queries\n"
        "        if type(decoder_output_layer) is not int or decoder_output_layer not in (0, -1):\n"
        "            raise ValueError('decoder_output_layer must be 0 or -1')\n"
        "        self.decoder_output_layer = decoder_output_layer",
        "num_queries=args.num_queries,": "num_queries=args.num_queries,\n"
        "        decoder_output_layer=getattr(args, 'decoder_output_layer', 0),",
        "self.additional_pos_embed.weight)[0]": "self.additional_pos_embed.weight)",
        "self.pos.weight)[0]": "self.pos.weight)",
        "a_hat = self.action_head(hs)": "hs = hs[self.decoder_output_layer]  # [layer, batch, query, hidden]\n"
        "        a_hat = self.action_head(hs)",
    }
    for old, new in replacements.items():
        assert old in text, f"找不到预期源码: {old}"
        text = text.replace(old, new)

    compile(text, str(path), "exec")
    path.write_text(text)

    # 用当前 torchvision 权重接口；仅在显式设置环境变量后下载权重。
    path = target / "detr/models/backbone.py"
    text = path.read_text()
    old = "pretrained=is_main_process(),"
    assert old in text
    text = "import os\n" + text
    text = text.replace(
        old,
        "weights=(torchvision.models.get_model_weights(name).DEFAULT "
        'if os.environ.get("ACT_PRETRAINED", "0") == "1" else None),',
    )
    compile(text, str(path), "exec")
    path.write_text(text)

    print("PASS: 已创建适配副本", target.resolve())


if __name__ == "__main__":
    main()
