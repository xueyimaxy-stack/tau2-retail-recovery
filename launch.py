"""Interactive local preflight. It never stores the user's token."""
import getpass
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import requests
from research.config import API_BASE, MODEL

ROOT = Path(__file__).resolve().parent


def check(key):
    if not key or not all("!" <= char <= "~" for char in key):
        raise SystemExit("密钥为空或含空白、控制字符或非 ASCII 字符，未发送。请重新复制完整密钥。")
    try:
        response = requests.get(
            API_BASE + "/models",
            headers={"Authorization": "Bearer " + key},
            timeout=20, allow_redirects=False,
        )
        if response.status_code == 401:
            raise SystemExit("硅基流动未通过认证（HTTP 401）。请核对密钥、有效期和所属站点。")
        if response.status_code == 403:
            raise SystemExit("硅基流动拒绝访问模型列表（HTTP 403）。请检查权限，未执行推理。")
        if response.status_code != 200:
            raise SystemExit(f"模型列表请求未通过：HTTP {response.status_code}。未执行付费推理。")
        payload = response.json()
        if str(payload.get("code")) == "30014":
            raise SystemExit("硅基流动返回认证错误 30014。请核对密钥、有效期和所属站点。")
        entries = payload.get("data")
        if not isinstance(entries, list):
            raise SystemExit("接口未返回有效模型列表，请检查密钥和权限。")
        if MODEL.removeprefix("openai/") not in {item.get("id") for item in entries}:
            raise SystemExit("未在该密钥的模型列表中找到目标模型，未执行推理。")
    except (requests.RequestException, ValueError, AttributeError):
        raise SystemExit("无法读取模型列表，请核对中国站网络连接与密钥权限。") from None


def main():
    print("A4 | SiliconFlow 中国站 |", MODEL.removeprefix("openai/"))
    print("只向 api.siliconflow.cn 查询模型列表。不要在聊天或源代码里粘贴密钥。")
    key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not key and sys.stdin.isatty():
        key = getpass.getpass("请在本机输入新密钥（不回显、不保存；回车取消）：").strip()
    if not key:
        raise SystemExit("已取消，没有请求。")
    check(key)
    print("模型列表已确认。是否有推理额度须以实际调用为准。")
    print("直接回车：退出；1：Baseline 一题；2：任务 17 的在线故障对照；3：Baseline 全量 114 题。")
    choice = input("只有选择 1 / 2 / 3 才会调用付费模型：").strip()
    if choice not in {"1", "2", "3"}:
        return
    env = dict(os.environ, SILICONFLOW_API_KEY=key, LITELLM_LOCAL_MODEL_COST_MAP="True", LOGURU_LEVEL="CRITICAL")
    if choice == "2":
        out = "live-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        command = ["experiment.py", "--live", "--task", "17", "--out", out]
        print("最多 40 次模型请求，结果保存于", out)
    else:
        command = ["research/explore.py", "--num-tasks", "1" if choice == "1" else "114"]
        print("每题可能多轮调用模型；已评分的 exploration 记录会跳过。")
    if input("输入 RUN 开始计费，其他任意输入取消：").strip() != "RUN":
        return
    status = subprocess.call([sys.executable, "-Bu", *command], env=env, cwd=ROOT)
    if choice != "2":
        subprocess.run([sys.executable, "-B", "research/analyze.py"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-B", "research/analyze_failures.py"], cwd=ROOT, check=True)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
