using Attempt3.Pages;

namespace Attempt3
{
    public partial class AppShell : Shell
    {
        public AppShell()
        {
            InitializeComponent();
            Routing.RegisterRoute(nameof(PendulumPage), typeof(PendulumPage));
        }
    }
}
