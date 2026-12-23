using Attempt3.Pages;

namespace Attempt3
{
    public partial class MainPage : ContentPage
    {
        private bool _smallAngle = true;

        public MainPage()
        {
            InitializeComponent();
            ApplySmallAngleRange(SmallAngleCheckBox.IsChecked);
        }

        private void OnSmallAngleCheckedChanged(object? sender, CheckedChangedEventArgs e)
        {
            _smallAngle = e.Value;
            ApplySmallAngleRange(e.Value);
        }

        private void ApplySmallAngleRange(bool isSmallAngle)
        {
            double min = isSmallAngle ? -30.0 : 0.0;
            double max = isSmallAngle ? 30.0 : 360.0;

            AngleSlider.Minimum = min;
            AngleSlider.Maximum = max;

            if (AngleSlider.Value < min)
                AngleSlider.Value = min;
            else if (AngleSlider.Value > max)
                AngleSlider.Value = max;
        }

        private async void OnPendulumClicked(object? sender, EventArgs e)
        {
            double gravity = double.TryParse(GravityEntry.Text, out double g) ? g : 9.81;
            double length = double.TryParse(LengthEntry.Text, out double l) ? l : 1.0;
            double initialAngle = AngleSlider.Value * Math.PI / 180.0;
            double initialVelocity = double.TryParse(VelocityEntry.Text, out double vel)
                ? vel / 180.0 * Math.PI
                : 0.0;

            var navigationParam = new Dictionary<string, object>
            {
                { "gravity", gravity },
                { "length", length },
                { "angle", initialAngle },
                { "velocity", initialVelocity },
                { "smallAngle", _smallAngle },
            };

            await AppShell.Current.GoToAsync(nameof(PendulumPage), navigationParam);
        }
    }
}