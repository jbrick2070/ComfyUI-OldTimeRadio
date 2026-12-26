#!/bin/bash
# Builds the bench for the Mac with the app's own code. $ORT holds ONNX Runtime's onnxruntime.xcframework; the result goes in $1.
set -e
cd "$(dirname "$0")"; : "${ORT:?set ORT}"; mkdir -p "$1"
F="$ORT/ios-arm64_x86_64-maccatalyst"; SDK=$(xcrun --sdk macosx --show-sdk-path); T="-target arm64-apple-ios26.0-macabi"
clang++ -std=c++20 -fobjc-arc -O2 $T -isysroot "$SDK" -iframework "$SDK/System/iOSSupport/System/Library/Frameworks" -I "$F/onnxruntime.framework/Headers" -c ../ios/Onnx.mm -o "$1/Onnx.o"
swiftc -O -parse-as-library -D BENCH $T -sdk "$SDK" -Fsystem "$SDK/System/iOSSupport/System/Library/Frameworks" -import-objc-header ../ios/Onnx.h ../ios/{Release,Script,Ledger,Visuals,Looks,Assembly,Casting,Banks,Feeds,OwnBanks,Pronounce,Score,Band,Magenta,Sound,Loudness,Rooms,Paper,Figure,Sets,Projector,Shadow,PaintRoom,Depth,Panels,Painter,Mouths,Lips,MovieMaker,Gauge,AIDirector,Poster,Bench}.swift main.swift "$1/Onnx.o" -F "$F" -framework onnxruntime -framework CoreML -lc++ -o "$1/bench"
