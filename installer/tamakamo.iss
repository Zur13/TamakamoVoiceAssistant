; SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
; SPDX-License-Identifier: GPL-3.0-or-later
; Per-user installer (INS-1, INS-3, INS-6, INS-7). Built by installer/build.py, which passes
; AppVersion and Stage (the folder to install).

#ifndef AppVersion
  #error "build with installer/build.py --compile"
#endif

[Setup]
AppId={{7E0C9C3B-52B4-4C8E-9F6A-2D2B6C4A9E51}
AppName=Tamakamo Voice Assistant
AppVersion={#AppVersion}
AppPublisher=Tamakamo Voice Assistant contributors
AppPublisherURL=https://github.com/Zur13/TamakamoVoiceAssistant
AppSupportURL=https://github.com/Zur13/TamakamoVoiceAssistant/issues
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\Tamakamo
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
AppMutex=Local\Tamakamo.VoiceAssistant
LicenseFile=..\LICENSE
OutputBaseFilename=TamakamoSetup-{#AppVersion}
UninstallDisplayName=Tamakamo Voice Assistant
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"

[CustomMessages]
en.NotTested=This version of Windows has not been tested; Tamakamo is made for Windows 11. Install anyway?
ru.NotTested=Эта версия Windows не проверялась; Tamakamo сделан для Windows 11. Всё равно установить?
en.StartApp=Start Tamakamo
ru.StartApp=Запустить Tamakamo
en.RemoveTitle=What else should be removed?
ru.RemoveTitle=Что ещё удалить?
en.RemoveModels=Downloaded models
ru.RemoveModels=Загруженные модели
en.RemoveSettings=Settings, commands and scripts
ru.RemoveSettings=Настройки, команды и скрипты
en.RemoveData=Voice recordings, logs and history
ru.RemoveData=Записи голоса, журналы и историю

[InstallDelete]
; an upgrade replaces the interpreter and packages completely; settings and data live elsewhere (INS-7)
Type: filesandordirs; Name: "{app}\python"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Tamakamo"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m tamakamo"; WorkingDir: "{app}"

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-m tamakamo"; WorkingDir: "{app}"; Description: "{cm:StartApp}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
var
  RemoveFlags: String;

function InitializeSetup(): Boolean;
var
  Version: TWindowsVersion;
begin
  Result := True;
  GetWindowsVersionEx(Version);
  if (Version.Major = 10) and (Version.Build < 22000) and not WizardSilent() then
    Result := MsgBox(CustomMessage('NotTested'), mbConfirmation, MB_YESNO) = IDYES;
end;

function NewBox(Form: TSetupForm; const Caption: String; Top: Integer; Checked: Boolean): TNewCheckBox;
begin
  Result := TNewCheckBox.Create(Form);
  Result.Parent := Form;
  Result.Left := ScaleX(16);
  Result.Top := ScaleY(Top);
  Result.Width := Form.ClientWidth - ScaleX(32);
  Result.Caption := Caption;
  Result.Checked := Checked;
end;

{ INS-6: three checkboxes; recordings, logs and history checked by default. A silent uninstall keeps everything. }
function InitializeUninstall(): Boolean;
var
  Form: TSetupForm;
  Models, Settings, Data: TNewCheckBox;
  Ok, Cancel: TNewButton;
begin
  Result := True;
  RemoveFlags := '';
  if UninstallSilent() then
    Exit;
  Form := CreateCustomForm(ScaleX(400), ScaleY(150), False, True);
  try
    Form.Caption := CustomMessage('RemoveTitle');
    Models := NewBox(Form, CustomMessage('RemoveModels'), 16, False);
    Settings := NewBox(Form, CustomMessage('RemoveSettings'), 44, False);
    Data := NewBox(Form, CustomMessage('RemoveData'), 72, True);
    Ok := TNewButton.Create(Form);
    Ok.Parent := Form;
    Ok.Caption := SetupMessage(msgButtonOK);
    Ok.ModalResult := mrOk;
    Ok.Default := True;
    Ok.SetBounds(Form.ClientWidth - ScaleX(176), ScaleY(110), ScaleX(75), ScaleY(25));
    Cancel := TNewButton.Create(Form);
    Cancel.Parent := Form;
    Cancel.Caption := SetupMessage(msgButtonCancel);
    Cancel.ModalResult := mrCancel;
    Cancel.Cancel := True;
    Cancel.SetBounds(Form.ClientWidth - ScaleX(91), ScaleY(110), ScaleX(75), ScaleY(25));
    Result := Form.ShowModal() = mrOk;
    if Models.Checked then RemoveFlags := RemoveFlags + ' --models';
    if Settings.Checked then RemoveFlags := RemoveFlags + ' --settings';
    if Data.Checked then RemoveFlags := RemoveFlags + ' --data';
  finally
    Form.Free();
  end;
end;

{ Before the program files go: the app itself removes the autostart entry and the checked parts. }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Code: Integer;
begin
  if CurUninstallStep = usUninstall then
    Exec(ExpandConstant('{app}\python\pythonw.exe'), '-m tamakamo.app.uninstall' + RemoveFlags,
      ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code);
end;
