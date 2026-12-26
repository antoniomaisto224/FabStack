; Inno Setup script for FabStack (Windows).
;
; Run via build_windows.ps1, which builds the PyInstaller dist/FabStack
; folder first and then invokes ISCC against this script with
; /DMyAppVersion=<version> pulled from fabstack/version.py.
;
; Requires Inno Setup (https://jrsoftware.org/isdl.php) installed on the
; Windows machine doing the build.

#define MyAppName "FabStack"
#define MyAppPublisher "Antonio Maisto"
#define MyAppExeName "FabStack.exe"
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
#ifndef MyAppYear
  #define MyAppYear "2026"
#endif

[Setup]
AppId={{E7A1F2B3-6C4D-4E8A-9F1B-2D3C4E5F6A7B}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppCopyright=Copyright (C) {#MyAppYear} {#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=dist
OutputBaseFilename=FabStack-Setup
SetupIconFile=fabstack\assets\iconlogo.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}
VersionInfoVersion={#MyAppVersion}
VersionInfoCompany={#MyAppPublisher}
VersionInfoDescription=FabStack Setup
VersionInfoCopyright=Copyright (C) {#MyAppYear} {#MyAppPublisher}
VersionInfoProductName={#MyAppName}
VersionInfoProductTextVersion={#MyAppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "dist\FabStack\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent

[Code]
{ Offer to delete the AI model and the settings together with the program. A
  silent uninstall keeps them. Only files made by FabStack are deleted. }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep <> usPostUninstall then
    exit;
  DataDir := ExpandConstant('{userappdata}\FabStack');
  if not DirExists(DataDir) then
    exit;
  if SuppressibleMsgBox(
    'Also delete the AI model and your materials and step settings?' + #13#10 + #13#10 +
    'Your saved processes (.fab files) are not touched.',
    mbConfirmation, MB_YESNO, IDNO) <> IDYES then
    exit;
  DeleteFile(DataDir + '\Mistral-7B-Instruct-v0.3-IQ4_XS.gguf');
  DelTree(DataDir + '\materials_library.json*', False, True, False);
  DelTree(DataDir + '\method_defaults.json*', False, True, False);
  DelTree(DataDir + '\method_recipes.json*', False, True, False);
  DelTree(DataDir + '\parameter_defaults.json*', False, True, False);
  { Only succeeds when nothing else is in the folder. }
  RemoveDir(DataDir);
  RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, 'Software\FabStack\FabStack');
  RegDeleteKeyIfEmpty(HKEY_CURRENT_USER, 'Software\FabStack');
end;
