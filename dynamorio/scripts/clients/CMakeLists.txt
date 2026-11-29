# SPDX-License-Identifier: MIT
# Builds the dbtprof evaluation client against the DynamoRIO build tree.
# cmake -G Ninja -DDynamoRIO_DIR=<dynamorio/build/release/cmake> <this dir>
cmake_minimum_required(VERSION 3.14)
project(dbtprof C)
find_package(DynamoRIO REQUIRED)
add_library(dbtprof SHARED dbtprof.c metal_capture.c)
set_source_files_properties(metal_capture.c PROPERTIES COMPILE_OPTIONS "-fblocks")
configure_DynamoRIO_client(dbtprof)
use_DynamoRIO_extension(dbtprof drmgr)
use_DynamoRIO_extension(dbtprof drreg)
use_DynamoRIO_extension(dbtprof drx)
use_DynamoRIO_extension(dbtprof drwrap)
use_DynamoRIO_extension(dbtprof drsyms)
