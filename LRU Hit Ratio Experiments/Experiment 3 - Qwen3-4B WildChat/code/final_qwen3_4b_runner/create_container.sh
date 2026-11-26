#!/usr/bin/env bash
set -euo pipefail
CONTAINER_NAME=${CONTAINER_NAME:-qwen3-4b-reproduction}
SERVING_IMAGE=${SERVING_IMAGE:?set SERVING_IMAGE}
HOST_PACKAGE_DIR=${HOST_PACKAGE_DIR:?set HOST_PACKAGE_DIR to the extracted package}
HOST_MODEL_DIR=${HOST_MODEL_DIR:?set HOST_MODEL_DIR to Qwen3-4B weights}
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER_NAME" --privileged --ipc=host --net=host --shm-size=32g \
  -v /dev:/dev -v "$HOST_PACKAGE_DIR:/artifact" -v "$HOST_MODEL_DIR:/models/Qwen3-4B:ro" \
  "$SERVING_IMAGE" sleep infinity
