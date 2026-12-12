using System;
using System.Linq;
using BenchmarkDotNet.Running;
using Glacier.Gpu.Benchmarks;

Console.WriteLine("Glacier.Gpu Benchmarks Runner");
Console.WriteLine("=============================");

if (args.Length > 0 && (args.Contains("--bdn", StringComparer.OrdinalIgnoreCase) ||
                        args.Contains("--filter", StringComparer.OrdinalIgnoreCase) ||
                        args.Contains("--job", StringComparer.OrdinalIgnoreCase)))
{
    string[] bdnArgs = args.Where(a => !a.Equals("--bdn", StringComparison.OrdinalIgnoreCase)).ToArray();
    BenchmarkSwitcher.FromAssembly(typeof(DispatchBenchmarks).Assembly).Run(bdnArgs);
    return;
}

// Run Real-World Impact Benchmarks (Tokens/sec, VRAM Ceilings, Wave32 vs Wave64)
RealWorldBenchmarks.RunAll();

Console.WriteLine("All real-world benchmarks completed successfully.");
