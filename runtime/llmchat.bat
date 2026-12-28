@echo off
rem Wrapper: launch ..\llmchat\llmchat.bat (it cd's to its own folder and reads config.json / passes args).
call "%~dp0..\llmchat\llmchat.bat" %*
