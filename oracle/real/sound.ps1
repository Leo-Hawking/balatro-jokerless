# Records the sound of one program and nothing else on the computer. Started in the background by run.ps1; it ends when that program closes.
# Usage: sound.ps1 -Id <process id> -Out <wav>. A .json file of the same name holds the time of the first sample (utc, in seconds since 1970, on the same clock as file times).
# It uses the process loopback of Windows (ActivateAudioInterfaceAsync, Windows 10 version 2004 or later).
param([int]$Id, [string]$Out)
$ErrorActionPreference = 'Stop'
Add-Type -Language CSharp -TypeDefinition @'
using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

[ComImport, Guid("72A22D78-CDE4-431D-B8CC-843A71199B6D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IAsyncOperation { void GetActivateResult(out int hr, [MarshalAs(UnmanagedType.IUnknown)] out object client); }
[ComImport, Guid("41D949AB-9862-444A-80F6-C261334DA5EB"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ICompletionHandler { void ActivateCompleted(IAsyncOperation op); }
[ComImport, Guid("94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IAgileObject { }
[ComImport, Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IAudioClient {
  [PreserveSig] int Initialize(int mode, uint flags, long buffer, long period, IntPtr format, IntPtr session);
  [PreserveSig] int GetBufferSize(out uint frames);
  [PreserveSig] int GetStreamLatency(out long latency);
  [PreserveSig] int GetCurrentPadding(out uint frames);
  [PreserveSig] int IsFormatSupported(int mode, IntPtr format, out IntPtr closest);
  [PreserveSig] int GetMixFormat(out IntPtr format);
  [PreserveSig] int GetDevicePeriod(out long normal, out long least);
  [PreserveSig] int Start();
  [PreserveSig] int Stop();
  [PreserveSig] int Reset();
  [PreserveSig] int SetEventHandle(IntPtr handle);
  [PreserveSig] int GetService(ref Guid iid, [MarshalAs(UnmanagedType.IUnknown)] out object service);
}
[ComImport, Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IAudioCaptureClient {
  [PreserveSig] int GetBuffer(out IntPtr data, out uint frames, out uint flags, out ulong position, out ulong clock);
  [PreserveSig] int ReleaseBuffer(uint frames);
  [PreserveSig] int GetNextPacketSize(out uint frames);
}

public class Handler : ICompletionHandler, IAgileObject {
  public ManualResetEvent Done = new ManualResetEvent(false);
  public object Client; public int Error;
  public void ActivateCompleted(IAsyncOperation op) { op.GetActivateResult(out Error, out Client); Done.Set(); }
}

public static class Ear {
  const int Rate = 48000, Frame = 4; // stereo, 16 bit
  [DllImport("Mmdevapi.dll", ExactSpelling = true, PreserveSig = true)]
  static extern int ActivateAudioInterfaceAsync([MarshalAs(UnmanagedType.LPWStr)] string path, ref Guid iid, IntPtr options, ICompletionHandler handler, out IAsyncOperation op);

  static void Must(int hr, string what) { if (hr < 0) throw new Exception(what + " 0x" + hr.ToString("X8")); }
  static double Now() { return (double)Stopwatch.GetTimestamp() / Stopwatch.Frequency; }

  static IAudioClient Open(int pid) {
    IntPtr some = Marshal.AllocHGlobal(12), variant = Marshal.AllocHGlobal(24);
    Marshal.WriteInt32(some, 0, 1);    // process loopback
    Marshal.WriteInt32(some, 4, pid);
    Marshal.WriteInt32(some, 8, 0);    // together with the processes it starts
    for (int i = 0; i < 24; i += 4) Marshal.WriteInt32(variant, i, 0);
    Marshal.WriteInt16(variant, 0, 65); // VT_BLOB
    Marshal.WriteInt32(variant, 8, 12);
    Marshal.WriteIntPtr(variant, 16, some);
    Guid iid = typeof(IAudioClient).GUID;
    Handler h = new Handler(); IAsyncOperation op;
    Must(ActivateAudioInterfaceAsync("VAD\\Process_Loopback", ref iid, variant, h, out op), "ActivateAudioInterfaceAsync");
    if (!h.Done.WaitOne(5000)) throw new Exception("the recording interface did not answer");
    Must(h.Error, "GetActivateResult");
    IntPtr format = Marshal.AllocHGlobal(18); // WAVEFORMATEX
    Marshal.WriteInt16(format, 0, 1); Marshal.WriteInt16(format, 2, 2); Marshal.WriteInt32(format, 4, Rate); Marshal.WriteInt32(format, 8, Rate * Frame);
    Marshal.WriteInt16(format, 12, Frame); Marshal.WriteInt16(format, 14, 16); Marshal.WriteInt16(format, 16, 0);
    IAudioClient client = (IAudioClient)h.Client;
    Must(client.Initialize(0, 0x00020000 | 0x00040000 | 0x80000000 | 0x08000000, 2000000, 0, format, IntPtr.Zero), "Initialize"); // loopback, event notification, automatic format conversion; a buffer of 0.2 seconds
    return client;
  }

  static void Header(BinaryWriter w, long bytes) {
    w.Seek(0, SeekOrigin.Begin);
    w.Write(0x46464952); w.Write((uint)(36 + bytes)); w.Write(0x45564157); w.Write(0x20746D66); w.Write(16);
    w.Write((short)1); w.Write((short)2); w.Write(Rate); w.Write(Rate * Frame); w.Write((short)Frame); w.Write((short)16);
    w.Write(0x61746164); w.Write((uint)bytes);
  }

  static void Record(int pid, string path) {
    Process target = Process.GetProcessById(pid);
    IAudioClient client = Open(pid);
    AutoResetEvent ready = new AutoResetEvent(false);
    Must(client.SetEventHandle(ready.SafeWaitHandle.DangerousGetHandle()), "SetEventHandle");
    Guid iid = typeof(IAudioCaptureClient).GUID; object service;
    Must(client.GetService(ref iid, out service), "GetService");
    IAudioCaptureClient capture = (IAudioCaptureClient)service;
    long written = 0, filled = 0; int packets = 0; double start = 0, utc = 0, drift = 0;
    using (BinaryWriter w = new BinaryWriter(File.Create(path))) {
      Header(w, 0);
      Must(client.Start(), "Start");
      start = Now(); utc = (DateTime.UtcNow - new DateTime(1970, 1, 1)).TotalSeconds;
      byte[] buffer = new byte[0];
      while (!target.HasExited) {
        ready.WaitOne(50);
        uint next;
        while (capture.GetNextPacketSize(out next) >= 0 && next > 0) {
          IntPtr data; uint frames, flags; ulong position, clock;
          Must(capture.GetBuffer(out data, out frames, out flags, out position, out clock), "GetBuffer");
          double at = clock > 0 ? clock / 1e7 : Now() - (double)frames / Rate;
          if (packets == 0 && at < start) { utc -= start - at; start = at; }
          long should = (long)Math.Round((at - start) * Rate); // the sample at which this packet should start; nothing arrives while it is silent, so the gap is filled with silence
          if (packets > 0) drift = Math.Max(drift, Math.Abs(should - written) / (double)Rate);
          if (should - written > Rate / 50) { w.Write(new byte[(should - written) * Frame]); filled += should - written; written = should; }
          int n = (int)frames * Frame;
          if (buffer.Length < n) buffer = new byte[n];
          if ((flags & 2) != 0) Array.Clear(buffer, 0, n); else Marshal.Copy(data, buffer, 0, n); // 2 means that the packet is silent
          w.Write(buffer, 0, n);
          Must(capture.ReleaseBuffer(frames), "ReleaseBuffer");
          written += frames; packets++;
        }
      }
      client.Stop();
      Header(w, written * Frame);
    }
    File.WriteAllText(Path.ChangeExtension(path, ".json"), "{\"utc\": " + utc.ToString("F3") + ", \"rate\": " + Rate + ", \"frames\": " + written + ", \"packets\": " + packets + ", \"filled\": " + filled + ", \"largest_gap\": " + drift.ToString("F3") + "}");
  }

  public static void Run(int pid, string path) {
    Exception wrong = null;
    Thread t = new Thread(delegate() { try { Record(pid, path); } catch (Exception e) { wrong = e; } });
    t.SetApartmentState(ApartmentState.MTA); t.Start(); t.Join();
    if (wrong != null) throw wrong;
  }
}
'@
[Ear]::Run($Id, $Out)
