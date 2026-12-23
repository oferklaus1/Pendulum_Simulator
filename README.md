A .NET MAUI / WinUI 3 desktop pendulum simulator that models the motion by using a small angle approximation for sine (SmallAnglePendulum) or by predicting the pendulum's angle using a Python/PyTorch Physics-Informed Neural Network worker (PinnRunner + worker.py + network.py).

**Note:**
This project is ongoing and right now serves mostly as a proof of concept. Improved training efficiency, additional modeling methods (by exact physics formula or by using a Tailor series) are planned for further iterations.
**Rationale:**
After working through the pendulum differential equations, I built this project to explore cross-platform architecture in .NET MAUI. My plan was to start by using a small angle approximation to build the project outline and later implement the full physics. During work I came across the concept of a Physics-Informed Neural Network (PINN) and decided to pivot to it as it appeared
to be a useful tool worth learning. Due to hardware constraints I decided to not train the model on all relevant parameters but keep gravity, length, initial angle and initial velocity not conditioned across a broad parameter sweep; instead, gravity, length, initial angle, and initial velocity are supplied per run while the worker trains on demandits.
Both the small angle approximator and the PINN use the pendulum's guiding differential function: d2θ/dt2+g/l*sin(θ) = 0.

**End-to-End FlowUser Input & Mode Selection:**
On MainPage, the user enters gravity (g), rod length (l), initial angle (theta_0), and initial angular velocity (omega_0), and chooses whether to run the small-angle approximation (SmallAnglePendulum, UI slider range -30° to 30°) or launch the PINN path (0° to 360° slider range). Parameters are passed via Shell navigation into PendulumPage and bound to a PendulumModel ViewModel.Background.

**Worker Execution:**
For non-small-angle runs, PendulumPage disables startBtn, creates a CancellationTokenSource, and invokes PinnRunner.RunAsync, which spawns the local .venv Python process running worker.py with PYTHONUNBUFFERED=1 and writes results atomically to a json file (pinn_result.json) located in FileSystem.CacheDirectory.
**Training & Streaming:** worker.py trains Predictor from network.py on using PyTorch (normalizing time via tau = t / t_max inside Predictor.forward), streaming step lines back to PendulumPage over stdout while keeping the UI responsive. Due to the lack of a sufficiently novel GPU, training happens on the CPU, prolonging training time. Set the step count and cancellation time according to your hardware's capabilities (the device can be changed by editing worker.py). You can find the optimal learning rate for the step count by running tuner.py in the python folder.
**Playback & Reset:** Once worker.py exits with code 0, PinnModeledPendulum.SetResult validates that t and theta have matching lengths (>= 2), resets the ViewModel, re-enables startBtn, and interpolates angles across the returned time grid.
**Architecture & Current File Roles**: 
1. .NET MAUI / WinUI 3 Simulator (Attempt3):
MainPage.xaml / MainPage.xaml.cs: Parameter inputs, small-angle checkbox/slider range switching, and Shell navigation (AppShell.Current.GoToAsync).
Pages/PendulumPage.xaml / Pages/PendulumPage.xaml.cs: IQueryAttributable entry point, ViewModel swapping, generation/cancellation guards, PinnRunner orchestration, and OnDisappearing / OnMainMenuClicked cleanup.PageModels/PendulumModel.cs — MVVM ViewModel managing the IDispatcherTimer, Stopwatch, ElapsedSeconds, kinematics visibility, and IsTraining / TrainingStatus.
Models/Pendulum.cs: Base abstraction (length, gravity, angle, UpdateState, Reset). The UpdateState function sets the pendulum's angle (as well as velocity and acceleration for small angle pendulums) for the time input, in each case according to the selected architechture.
Models/SmallAnglePendulum.cs: Harmonic oscillator with velocity and acceleration kinematics. The UpdateState uses the pendulum's differential equation, which solving gives you the equation:
theta(t)=Acos(omega*t)+Bsin(omega*t) where omega=sqrt(g/l) and A, B can be calculating using the initial conditions.
Models/PinnModeledPendulum.cs: Stores PendulumRunResult and interpolates theta(t) via binary search (SupportsKinematics => false).
Models/PinnRunner.cs: Process spawner, stdout/stderr readers, process-tree kill on cancellation, and JSON deserializer.

2.Python PINN Files: 
The only essential ones are worker.py and network.py, but some extra ones are provided to make future updates simpler.
worker.py: CLI entry point launched by PinnRunner.RunAsync; runs the training loop, samples theta over t, and performs atomic JSON output (write_json_atomic).
network.py: Defines Predictor(nn.Module) with Tanh layers, Adam, and CosineAnnealingLR, plus physics/initial-condition loss.
verifier.py: Facilitates verifying the model's accuracy by providing numerical solutions to the ODE and comparing them against the predictions.
tuner.py: Facilitates hyperparameter tuning to find out the best training parameters depending on your hardware and time requisites.
main.py: contains a user-friendly menu to implement training, testing or verifying using the model.


**How to Configure and Load pinn.local.json**:
PendulumPage.ResolveWorkerPaths() checks environment variables first (BaseDir, PythonExe1, PythonExe2, PythonExe3, WorkerScript), and otherwise reads pinn.local.json from AppContext.BaseDirectory.Create pinn.local.json with the folder segments that Path.Combine joins:{
  "BaseDir": "C:\\cs\\ProjectsFolder\\pendulum simulator\\PINN pendulum",
  "PythonExe1": ".venv",
  "PythonExe2": "Scripts",
  "PythonExe3": "python.exe",
  "WorkerScript": "worker.py"
}
Place it in the build output directory (next to Attempt3.exe), for example:PlaintextAttempt3\bin\Debug\net9.0-windows10.0.19041.0\win10-x64\pinn.local.json
Keep it across rebuilds (recommended): Because bin/ can be wiped on Clean/Rebuild, store a template/local copy outside bin/ (or keep pinn.local.json gitignored in the project root) and copy it into the output folder with a MSBuild target in Attempt3.csproj:XML<Target Name="CopyPinnLocalConfig" AfterTargets="Build" Condition="Exists('$(ProjectDir)pinn.local.json')">
  <Copy SourceFiles="$(ProjectDir)pinn.local.json" DestinationFolder="$(OutDir)" SkipUnchangedFiles="true" />
</Target>
Running the AppEnsure the .NET 9 MAUI/WinUI workload and the Python .venv (with PyTorch installed) are in place.Confirm pinn.local.json resolves to an existing python.exe and worker.py (or export the five environment variables).
Build and run Attempt3 from Visual Studio 2022 or dotnet run -f net9.0-windows10.0.19041.0.Choose parameters on MainPage, navigate to PendulumPage, wait for startBtn to re-enable on PINN runs, and use Start, Stop, Reset, or To Main Menu.
