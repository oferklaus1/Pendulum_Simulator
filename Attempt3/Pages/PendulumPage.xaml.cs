using Attempt3.Models;
using Attempt3.PageModels;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Threading;

namespace Attempt3.Pages
{
    public partial class PendulumPage : ContentPage, IQueryAttributable
    {
        public PendulumModel _viewModel { get; private set; }
        private double _initialAngle;
        private double _initialVelocity;

        private CancellationTokenSource? _workerCts;
        private int _queryGeneration;

        public PendulumPage()
        {
            InitializeComponent();
            _viewModel = new PendulumModel(Dispatcher.CreateTimer(), new SmallAnglePendulum());
            BindingContext = _viewModel;
            _initialAngle = _viewModel.P.angle;
            _initialVelocity = _viewModel.P.AngularVelocity ?? 0.0;
        }

        protected override void OnDisappearing()
        {
            base.OnDisappearing();
            Interlocked.Increment(ref _queryGeneration);
            SafeCancelAndDispose(ref _workerCts);
            _viewModel.Pause();
        }

        private void OnStartClicked(object sender, EventArgs e) => _viewModel.Start();

        private void OnPauseClicked(object sender, EventArgs e) => _viewModel.Pause();

        private void OnResetClicked(object sender, EventArgs e) => _viewModel.Reset(_initialAngle, _initialVelocity);

        public async void ApplyQueryAttributes(IDictionary<string, object> query)
        {
            if (query is null || query.Count == 0)
                return;

            int generation = Interlocked.Increment(ref _queryGeneration);
            double length = 1.0;
            double gravity = 9.81;

            if (query.TryGetValue("length", out var lenObj) && TryParseQueryDouble(lenObj, out var parsedLen))
                length = parsedLen;

            if (query.TryGetValue("gravity", out var gravObj) && TryParseQueryDouble(gravObj, out var parsedGrav))
                gravity = parsedGrav;

            if (query.TryGetValue("angle", out var angleObj) && TryParseQueryDouble(angleObj, out var parsedAngle))
                _initialAngle = parsedAngle;

            if (query.TryGetValue("velocity", out var veloObj) && TryParseQueryDouble(veloObj, out var parsedVelocity))
                _initialVelocity = parsedVelocity;

            if (!query.TryGetValue("smallAngle", out var sAngle) || !bool.TryParse(sAngle?.ToString(), out var smallAngle))
                return;

            Pendulum pendulum = smallAngle
                ? new SmallAnglePendulum(length, gravity, _initialAngle, _initialVelocity)
                : new PinnModeledPendulum(length, gravity, _initialAngle);

            var oldVm = _viewModel;
            var targetVm = new PendulumModel(Dispatcher.CreateTimer(), pendulum);
            _viewModel = targetVm;
            BindingContext = targetVm;
            oldVm.Dispose();
            targetVm.Reset(_initialAngle, _initialVelocity);

            if (smallAngle || pendulum is not PinnModeledPendulum pinnPendulum)
                return;

            var (pythonExe, workerScript) = ResolveWorkerPaths();
            SafeCancelAndDispose(ref _workerCts);

            var cts = new CancellationTokenSource(TimeSpan.FromSeconds(250));
            _workerCts = cts;
            string outputJson = Path.Combine(FileSystem.CacheDirectory, "pinn_result.json");

            startBtn.IsEnabled = false;
            targetVm.IsTraining = true;
            targetVm.TrainingStatus = "Starting PINN worker...";

            var sw = Stopwatch.StartNew();
            var progress = new Progress<string>(line =>
            {
                if (generation != Volatile.Read(ref _queryGeneration) || !ReferenceEquals(_viewModel, targetVm))
                    return;

                Debug.WriteLine($"[PINN] gen={generation} t={sw.Elapsed.TotalSeconds:F2}s: {line}");
            });

            try
            {
                PendulumRunResult res = await PinnRunner.RunAsync(
                    pythonExe,
                    workerScript,
                    outputJson,
                    length,
                    gravity,
                    _initialAngle,
                    _initialVelocity,
                    tMax: 15,
                    steps: 6000,
                    batchSize: 128,
                    lr: 0.006,
                    icWeight: 5,
                    progress: progress,
                    cancellationToken: cts.Token);

                Debug.WriteLine($"[PINN] gen={generation} finished in {sw.Elapsed.TotalSeconds:F2}s (status={res.Status}, tLen={res.T?.Length ?? -1}, thetaLen={res.Theta?.Length ?? -1})");

                if (generation != Volatile.Read(ref _queryGeneration) || cts.IsCancellationRequested)
                    return;

                pinnPendulum.SetResult(res);

                if (generation == Volatile.Read(ref _queryGeneration) && ReferenceEquals(_viewModel, targetVm))
                {
                    void ApplyCompletedState()
                    {
                        if (generation != Volatile.Read(ref _queryGeneration) || !ReferenceEquals(_viewModel, targetVm))
                            return;

                        targetVm.TrainingStatus = "Training complete.";
                        targetVm.Reset(_initialAngle, _initialVelocity);
                    }

                    if (MainThread.IsMainThread)
                        ApplyCompletedState();
                    else
                        Dispatcher.Dispatch(ApplyCompletedState);
                }
            }
            catch (OperationCanceledException)
            {
                Debug.WriteLine($"[PINN] gen={generation} canceled after {sw.Elapsed.TotalSeconds:F2}s");
            }
            catch (Exception ex)
            {
                Debug.WriteLine($"[PINN] gen={generation} failed after {sw.Elapsed.TotalSeconds:F2}s: {ex.Message}");

                if (generation != Volatile.Read(ref _queryGeneration))
                    return;

                if (ReferenceEquals(_viewModel, targetVm))
                    targetVm.TrainingStatus = "Training failed.";

                await MainThread.InvokeOnMainThreadAsync(() => DisplayAlert("PINN Worker Error", ex.Message, "OK"));
            }
            finally
            {
                if (ReferenceEquals(_workerCts, cts))
                    _workerCts = null;
                SafeCancelAndDispose(ref cts);

                int curGen = Volatile.Read(ref _queryGeneration);
                if (generation == curGen)
                {
                    void ApplyFinallyState()
                    {
                        if (generation != Volatile.Read(ref _queryGeneration))
                            return;

                        if (ReferenceEquals(_viewModel, targetVm))
                            targetVm.IsTraining = false;

                        startBtn.IsEnabled = true;
                        Debug.WriteLine($"[PINN] gen={generation} startBtn enabled");
                    }

                    if (MainThread.IsMainThread)
                        ApplyFinallyState();
                    else
                        Dispatcher.Dispatch(ApplyFinallyState);
                }
            }
        }

        private sealed record PinnConfig(
            string? BaseDir,
            string? PythonExe1,
            string? PythonExe2,
            string? PythonExe3,
            string? WorkerScript
        );

        private static (string PythonExe, string WorkerScript) ResolveWorkerPaths()
        {
            string? envBaseDir = Environment.GetEnvironmentVariable("BaseDir");
            string? pythonExe1 = Environment.GetEnvironmentVariable("PythonExe1");
            string? pythonExe2 = Environment.GetEnvironmentVariable("PythonExe2");
            string? pythonExe3 = Environment.GetEnvironmentVariable("PythonExe3");
            string? envWorkerScript = Environment.GetEnvironmentVariable("WorkerScript");

            if (!string.IsNullOrWhiteSpace(envBaseDir)
                && !string.IsNullOrWhiteSpace(pythonExe1)
                && !string.IsNullOrWhiteSpace(pythonExe2)
                && !string.IsNullOrWhiteSpace(pythonExe3)
                && !string.IsNullOrWhiteSpace(envWorkerScript))
            {
                string pythonExe = Path.Combine(envBaseDir, pythonExe1, pythonExe2, pythonExe3);
                string workerScript = Path.Combine(envBaseDir, envWorkerScript);
                return (pythonExe, workerScript);
            }

            string configPath = Path.Combine(AppContext.BaseDirectory, "pinn.local.json");
            if (File.Exists(configPath))
            {
                var cfg = JsonSerializer.Deserialize<PinnConfig>(File.ReadAllText(configPath));
                if (!string.IsNullOrWhiteSpace(cfg?.BaseDir)
                    && !string.IsNullOrWhiteSpace(cfg?.PythonExe1)
                    && !string.IsNullOrWhiteSpace(cfg?.PythonExe2)
                    && !string.IsNullOrWhiteSpace(cfg?.PythonExe3)
                    && !string.IsNullOrWhiteSpace(cfg?.WorkerScript))
                {
                    string pythonExe = Path.Combine(cfg.BaseDir, cfg.PythonExe1, cfg.PythonExe2, cfg.PythonExe3);
                    string workerScript = Path.Combine(cfg.BaseDir, cfg.WorkerScript);
                    return (pythonExe, workerScript);
                }
            }

            throw new FileNotFoundException(
                "Missing PINN worker paths. Create pinn.local.json (see pinn.example.json) or set BaseDir, PythonExe1, PythonExe2, PythonExe3, and WorkerScript.");
        }

        private async void OnMainMenuClicked(object sender, EventArgs e)
        {
            Interlocked.Increment(ref _queryGeneration);
            _viewModel.Pause();
            SafeCancelAndDispose(ref _workerCts);
            await Shell.Current.GoToAsync("..");
        }

        private static bool TryParseQueryDouble(object? raw, out double value)
        {
            value = 0;
            if (raw is null)
                return false;

            switch (raw)
            {
                case double d when !double.IsNaN(d) && !double.IsInfinity(d):
                    value = d;
                    return true;
                case float f when !float.IsNaN(f) && !float.IsInfinity(f):
                    value = f;
                    return true;
                case decimal m:
                    value = (double)m;
                    return true;
                case int i:
                    value = i;
                    return true;
                case long l:
                    value = l;
                    return true;
            }

            string? text = raw.ToString();
            if (string.IsNullOrWhiteSpace(text))
                return false;

            const NumberStyles styles = NumberStyles.Float | NumberStyles.AllowThousands;
            return double.TryParse(text, styles, CultureInfo.InvariantCulture, out value)
                || double.TryParse(text, styles, CultureInfo.CurrentCulture, out value);
        }

        private static void SafeCancelAndDispose(ref CancellationTokenSource? cts)
        {
            var current = Interlocked.Exchange(ref cts, null);
            if (current is null)
                return;
            try { current.Cancel(); } catch (ObjectDisposedException) { }
            try { current.Dispose(); } catch (ObjectDisposedException) { }
        }
    }
}