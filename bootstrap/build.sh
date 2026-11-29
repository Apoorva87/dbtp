#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
case "${1:-}" in
  frida)
    python3.11 bootstrap/fetch.py frida
    sh frida/scripts/build-fprof.sh
    sh frida/scripts/build-fprof-v2.sh
    sh framework/frida-count/build.sh
    ;;
  dynamorio)
    python3.11 bootstrap/fetch.py dynamorio
    bash dynamorio/scripts/build.sh release
    cmake -S dynamorio/scripts/clients -B dynamorio/build/dbtprof -G Ninja \
      "-DDynamoRIO_DIR=$ROOT/dynamorio/build/release/cmake"
    cmake --build dynamorio/build/dbtprof
    cmake -S dynamorio/scripts/clients -B dynamorio/build/dbtprof-count -G Ninja \
      "-DDynamoRIO_DIR=$ROOT/dynamorio/build/release/cmake"
    cmake --build dynamorio/build/dbtprof-count
    ;;
  qemu)
    python3.11 bootstrap/fetch.py qemu
    QEMU_PYTHON=$(command -v python3.14)
    mkdir -p qemu/build/qemu
    (
      cd qemu/build/qemu
      "$ROOT/qemu/src/configure" "--python=$QEMU_PYTHON" --target-list=aarch64-softmmu \
        --enable-plugins --enable-tcg --enable-hvf --enable-capstone --enable-slirp \
        --enable-virtfs --disable-docs "--prefix=$ROOT/qemu/build/install"
      ninja -j 16
      ninja -j 16 contrib-plugins test-plugins
    )
    sh qemu/scripts/plugin/build.sh
    ;;
  guest)
    python3.11 bootstrap/fetch.py debian
    images="$ROOT/qemu/build/images"
    disk="$images/guest.qcow2"
    vars="$images/vars.fd"
    qemu_img="$ROOT/qemu/build/qemu/qemu-img"
    source="$images/debian-13-nocloud-arm64-20261123-2671.qcow2"
    if [ ! -e "$disk" ]; then
      "$qemu_img" create -f qcow2 -F qcow2 -b "$source" "$disk" 12G
    fi
    if [ ! -e "$vars" ]; then
      cp qemu/build/qemu/pc-bios/edk2-aarch64-vars.fd "$vars"
    fi
    share="$ROOT/qemu/build/share"
    mkdir -p "$share/src" "$share/variants" "$share/tools" qemu/logs
    cp workloads/src/*.c "$share/src/"
    if [ -f workloads/src/gemm_sme.cpp ]; then
      cp workloads/src/gemm_sme.cpp "$share/src/"
    fi
    cp qemu/scripts/variants/weak_kernels.h "$share/variants/"
    cp qemu/scripts/guest/build_workloads.sh "$share/"
    cp qemu/scripts/timeit.c "$share/tools/"
    echo "Debian guest: fetching compiler, Linux kernel and libraries using apt."
    python3.11 qemu/scripts/vm.py --accel hvf --net --console qemu/logs/release-guest-packages.log \
      --cmdfile qemu/scripts/guest/setup1.cmds \
      --cmd 'DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libclang-rt-19-dev' \
      --cmd 'DEBIAN_FRONTEND=noninteractive apt-get install -y -t trixie-backports --no-install-recommends linux-image-arm64'
    python3.11 qemu/scripts/vm.py --accel tcg --console qemu/logs/release-guest-build.log \
      --cmd 'mkdir -p /mnt/host && mount -t 9p -o trans=virtio,version=9p2000.L host0 /mnt/host' \
      --cmd 'sh /mnt/host/build_workloads.sh'
    ;;
  tensorfold)
    python3.11 bootstrap/fetch.py tensorfold
    (cd tensorfold/src && zig build native -Dcpu=apple_m1 --prefix "$ROOT/tensorfold/install/build")
    ;;
  *)
    echo "Usage: sh bootstrap/build.sh {frida|dynamorio|qemu|guest|tensorfold}" >&2
    exit 2
    ;;
esac
