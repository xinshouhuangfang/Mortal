#!/usr/bin/env bash
# 构建原生离线 APK 的完整流水线（从仓库根或 android/ 目录运行均可）。
#
# 需要：JDK 17、Android SDK（platform-35 + build-tools 34 + NDK r27）、
#      cargo-ndk、gradle 8.9。产物：android/app/build/outputs/apk/debug/app-debug.apk
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

: "${JAVA_HOME:=$HOME/jdk}"
: "${ANDROID_HOME:=$HOME/Android/Sdk}"
: "${ANDROID_NDK_HOME:=$ANDROID_HOME/ndk/27.0.12077973}"
GRADLE="${GRADLE:-$HOME/gradle/gradle-8.9/bin/gradle}"

echo "==> [1/3] 导出 ONNX 模型 + 麻将牌贴图"
(cd mortal && python3 export_onnx.py)
(cd mortal && python3 convert_tiles.py)
mkdir -p android/app/src/main/assets
cp mortal/mortal_policy.onnx android/app/src/main/assets/

echo "==> [2/3] 交叉编译 Rust JNI 库（arm64-v8a + x86_64）"
for abi in arm64-v8a x86_64; do
  cargo ndk -t "$abi" -o android/jniLibs build -p mortal-android --release
  mkdir -p "android/app/src/main/jniLibs/$abi"
  cp "android/jniLibs/$abi/libmortal_android.so" "android/app/src/main/jniLibs/$abi/"
done

echo "==> [3/3] 构建 APK"
(cd android && "$GRADLE" :app:assembleDebug --no-daemon --console=plain)

echo
echo "完成：android/app/build/outputs/apk/debug/app-debug.apk"
