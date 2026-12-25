# 用游戏自带的 lua51.dll（LuaJIT 2.0.5）运行一个 Lua 脚本。
# 脚本里可用的全局变量：SRC 源码目录，IN 输入文件，OUT 输出文件。
param($Dll,$Script,$Src,$In,$Out)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @"
using System;using System.Runtime.InteropServices;
public static class K { [DllImport("kernel32",CharSet=CharSet.Unicode,SetLastError=true)] public static extern IntPtr LoadLibrary(string p); }
public static class L {
 [DllImport("lua51",CallingConvention=CallingConvention.Cdecl)] public static extern IntPtr luaL_newstate();
 [DllImport("lua51",CallingConvention=CallingConvention.Cdecl)] public static extern void luaL_openlibs(IntPtr s);
 [DllImport("lua51",CallingConvention=CallingConvention.Cdecl,CharSet=CharSet.Ansi)] public static extern int luaL_loadstring(IntPtr s,string c);
 [DllImport("lua51",CallingConvention=CallingConvention.Cdecl)] public static extern int lua_pcall(IntPtr s,int a,int r,int e);
 [DllImport("lua51",CallingConvention=CallingConvention.Cdecl)] public static extern IntPtr lua_tolstring(IntPtr s,int i,IntPtr l);
}
"@
if([K]::LoadLibrary($Dll) -eq [IntPtr]::Zero){ "load failed"; exit 1 }
$s=[L]::luaL_newstate(); [L]::luaL_openlibs($s)
$code="SRC=[[$Src]] IN=[[$In]] OUT=[[$Out]] dofile([[$Script]])"
$r=[L]::luaL_loadstring($s,$code); if($r -eq 0){$r=[L]::lua_pcall($s,0,0,0)}
if($r -ne 0){[Runtime.InteropServices.Marshal]::PtrToStringAnsi([L]::lua_tolstring($s,-1,[IntPtr]::Zero)); exit 1}
