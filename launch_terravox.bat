@echo off
cd /d "%~dp0"
set RUST_LOG=terravox=info,wgpu=warn,naga=warn
start "" "%~dp0terravox_studio.exe"
