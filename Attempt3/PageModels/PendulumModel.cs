using Attempt3.Models;
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Reflection.Metadata;
using System.Runtime.CompilerServices;

//handles the pendulum's run, timer, and stopping and resetting functionalities.

namespace Attempt3.PageModels
{
    public class PendulumModel : INotifyPropertyChanged, IDisposable
    {
        private readonly IDispatcherTimer _timer;
        private readonly Pendulum _p;
        private readonly Stopwatch _stopwatch = new();

        private double _elapsedSeconds;
        private bool _isRunning;
        private bool _disposed;

        public bool ShowKinematics => P is not null &&
            P.SupportsKinematics &&
            P.AngularVelocity is not null &&
            P.AngularAcceleration is not null;

        public string SpeedText => _p.AngularVelocity is double w ? $"{w:F2} rad/s" : "N/A";
        public string AccelerationText => _p.AngularAcceleration is double a ? $"{a:F2} rad/s²" : "N/A";

        public PendulumModel(IDispatcherTimer timer, Pendulum p)
        {
            _timer = timer;
            _timer.Interval = TimeSpan.FromMilliseconds(30);
            _timer.Tick += OnTimerTick;
            _p = p;
        }

        public double ElapsedSeconds
        {
            get => _elapsedSeconds;
            private set => SetProperty(ref _elapsedSeconds, value);
        }

        public Pendulum P => _p;
        public bool IsRunning => _isRunning;

        public void Start()
        {
            if (_disposed || _isRunning)
                return;

            _isRunning = true;
            _stopwatch.Restart();
            _timer.Start();
        }

        public void Pause()
        {
            _timer.Stop();
            _stopwatch.Stop();
            _isRunning = false;
        }

        public void Reset(double initialAngle, double? initialVelocity)
        {
            Pause();
            ElapsedSeconds = 0;
            _stopwatch.Reset();
            _p.Reset(initialAngle, initialVelocity);
            UpdateTelemetry(0);
        }

        public double NegativeDegrees => -P.angle * (180 / Math.PI);

        private string _trainingStatus = string.Empty;
        public string TrainingStatus
        {
            get => _trainingStatus;
            set => SetProperty(ref _trainingStatus, value);
        }

        private bool _isTraining;
        public bool IsTraining
        {
            get => _isTraining;
            set => SetProperty(ref _isTraining, value);
        }

        private void UpdateTelemetry(double time)
        {
            _p.UpdateState(time);
            OnPropertyChanged(nameof(P));
            OnPropertyChanged(nameof(NegativeDegrees));
            OnPropertyChanged(nameof(ShowKinematics));
            OnPropertyChanged(nameof(SpeedText));
            OnPropertyChanged(nameof(AccelerationText));
        }

        private void OnTimerTick(object? sender, EventArgs e)
        {
            if (_disposed || !_isRunning)
                return;

            double dt = Math.Min(_stopwatch.Elapsed.TotalSeconds, 0.1);
            _stopwatch.Restart();
            ElapsedSeconds += dt;
            UpdateTelemetry(ElapsedSeconds);
        }

        public event PropertyChangedEventHandler? PropertyChanged;

        private bool SetProperty<T>(ref T field, T value, [CallerMemberName] string? name = null)
        {
            if (EqualityComparer<T>.Default.Equals(field, value))
                return false;

            field = value;
            OnPropertyChanged(name);
            return true;
        }

        private void OnPropertyChanged([CallerMemberName] string? name = null) =>
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

        public void Dispose()
        {
            if (_disposed)
                return;

            _disposed = true;
            Pause();
            _timer.Tick -= OnTimerTick;
            Debug.WriteLine("[PINN] ViewModel disposed");
        }
    }
}