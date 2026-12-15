#include <ruckig/ruckig.hpp>
#include <cstdlib>
#include <iomanip>
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const double sdk_rate = std::stod(argv[1]);
    const int ticks = std::stoi(argv[2]);
    ruckig::Ruckig<1> trajectory(0.01);
    ruckig::InputParameter<1> command;
    ruckig::OutputParameter<1> output;
    command.control_interface = ruckig::ControlInterface::Velocity;
    command.max_acceleration = {10.0};
    command.max_jerk = {30.0};
    for (int tick = 0; tick < ticks + 120; ++tick) {
        command.target_velocity = {tick < ticks ? sdk_rate * 1.3 : 0.0};
        if (trajectory.update(command, output) < 0) return 1;
        std::cout << tick << ' ' << std::setprecision(17) << output.new_velocity[0] << '\n';
        output.pass_to_input(command);
    }
}
