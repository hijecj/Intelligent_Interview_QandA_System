from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="shibing624/text2vec-base-chinese",
    local_dir="./models/text2vec-base-chinese",
    endpoint="https://hf-mirror.com"  # 使用镜像
)