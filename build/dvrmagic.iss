; DVR Magic — installer Windows (Inno Setup 6)
; Membungkus hasil PyInstaller (folder DVRMagic) + ffmpeg jadi satu setup.exe.
; Penerima tidak perlu Python: semuanya sudah di dalam.

#define NamaApp "DVR Magic"
#define Versi "1.1.10"
#define Penerbit "masteguhaja"
#define FolderSumber "dist\DVRMagic"

[Setup]
AppId={{8F3A6C21-7D54-4E9B-A1C7-3B2E5D9F1A44}
AppName={#NamaApp}
AppVersion={#Versi}
AppPublisher={#Penerbit}
AppPublisherURL=https://www.youtube.com/@masteguhaja
DefaultDirName={autopf}\{#NamaApp}
UsePreviousAppDir=no
DefaultGroupName={#NamaApp}
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\DVRMagic.exe
OutputDir=installer
OutputBaseFilename=DVRMagic-Setup-{#Versi}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
MinVersion=10.0

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; Sumber tunggal: folder dist sudah memuat aplikasi + ckpts + ffmpeg.
; JANGAN menambah baris Source untuk ffmpeg lagi: dulu ffmpeg disalin dua kali
; (sekali lewat recursesubdirs, sekali eksplisit) dan itu membuat EstimatedSize
; di registry membengkak ~330 MB dari ukuran nyata di disk.
Source: "{#FolderSumber}\*"; DestDir: "{app}"; Excludes: "hw_pc.json,hw_cache.json"; Flags: ignoreversion recursesubdirs createallsubdirs
; catatan singkat
Source: "BACA-INI.txt"; DestDir: "{app}"; Flags: ignoreversion isreadme skipifsourcedoesntexist

[Icons]
Name: "{group}\{#NamaApp}"; Filename: "{app}\DVRMagic.exe"
Name: "{group}\Uninstall {#NamaApp}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#NamaApp}"; Filename: "{app}\DVRMagic.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\DVRMagic.exe"; Description: "{cm:LaunchProgram,{#NamaApp}}"; Flags: nowait postinstall skipifsilent