#!/bin/bash

current=`pwd`
rm -rf /tmp/labelSHARK/
mkdir -p /tmp/labelSHARK/
cp * /tmp/labelSHARK/
cp ../setup.py /tmp/labelSHARK/
cp ../infer.py /tmp/labelSHARK/
cp ../gpuLabelSHARK.def /tmp/labelSHARK/
cp -R ../labelSHARK/* /tmp/labelSHARK/
cd /tmp/labelSHARK/

tar -cvf "$current/gpuLabelSHARK_plugin.tar" --exclude=*.tar --exclude=build_plugin.sh --exclude=tests --exclude=__pycache__ --exclude=*.pyc *
