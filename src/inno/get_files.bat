@echo off
echo Copying files to inno folder...

REM Copy flm.exe from build folder
echo Copying flm.exe...
copy "..\build\flm.exe" "flm.exe"

REM Copy all DLL files from lib folder
echo Copying DLL files...
copy "..\lib\*.dll" "."
copy "..\lib\xrt\*.dll" "."

REM Copy model_list.json from root
echo Copying model_list.json...
copy "..\model_list.json" "model_list.json"
copy "..\model_info.json" "model_info.json"

REM Copy the license texts and third-party license notices from repo root
echo Copying license files...
copy "..\..\THIRD_PARTY_NOTICES.txt" "THIRD_PARTY_NOTICES.txt"
copy "..\..\LICENSE_RUNTIME.txt" "LICENSE_RUNTIME.txt"
copy "..\..\LICENSE_BINARY.txt" "LICENSE_BINARY.txt"

echo Done!
