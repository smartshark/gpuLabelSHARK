#!/bin/bash

current=`pwd`
rm -rf /tmp/gpuLabelSHARK/
mkdir -p /tmp/gpuLabelSHARK/
cp * /tmp/gpuLabelSHARK/
cp ../pyproject.toml /tmp/gpuLabelSHARK/
cp ../gpuLabelSHARK.def /tmp/gpuLabelSHARK/
cp -R ../gpulabelshark /tmp/gpuLabelSHARK/
cd /tmp/gpuLabelSHARK/

tar -cvf "$current/gpuLabelSHARK_plugin.tar" --exclude=*.tar --exclude=build_plugin.sh --exclude=__pycache__ --exclude=*.pyc *
