#include<iostream>
#include<fstream>
#include<iomanip>
#include<vector>
#include<map>
#include<string>
#include<algorithm>
#include<cmath>
#include<cstdlib>
#include<ctime>
#include<climits>
#include<cfloat>

//Lightweight 3D vector
struct Vec3D {
    double x, y, z;

    Vec3D() : x(0), y(0), z(0) {}
    Vec3D(double _x, double _y, double _z) : x(_x), y(_y), z(_z) {}

    static Vec3D Zero() { return Vec3D(0,0,0); }

    Vec3D operator+(const Vec3D& v) const { return Vec3D(x+v.x, y+v.y, z+v.z); }
    Vec3D operator-(const Vec3D& v) const { Vec3D(x-v.x, y-v.y, z-v.z); }
    Vec3D operator*(double s)       const { return Vec3D(x*s, y*s, z*s); }
    Vec3D operator/(double s)       const { return Vec3D(x/s, y/s, z/s); }

    Vec3D& operator += (const Vec3D& v){ x += v.x; y += v.y; z += v.z; return *this;}
    Vec3D& operator -= (const Vec3D& v){ x -= v.x; y -= v.y; z -= v.z; return *this;}
    Vec3D& operator *= (double s)      {x *= s; y *= s; z *= s; return *this; }
    Vec3D& operator /= (double s)      {x /= s; y /= s; z /= s; return *this; }

    double norm()   const{ return sqrt(x*x + y*y + z*z);}
    double squaredNorm() const { return x*x + y*y + z*z; }

    Vec3D normalized() const {
        double n = norm();
        if(n < 1e-9) return Vec3D::Zero();
        return Vec3D(x/n, y/n, z/n);
    }

    double distanceTo(const Vec3D& v) const{
        return (v - *this).norm();
    }
};

inline Vec3D operator*(double s, const Vec3D& v) {
    return Vec3D(v.x*s, v.y*s, v.z*s);
}

//Enums
enum DroneRole {LEADER = 0, SCOUT = 1, WORKER = 2, RELAY = 3, STANDBY  =4};
enum EnergyState { ENERGY_CRITICAL = 0, ENERGY_LOW = 1, ENERGY_MODERATE = 2, ENERGY_HIGH = 3};

//DroneState
struct DroneState {
    Vec3D position;
    Vec3D velocity;
    Vec3D acceleration;
    double yaw, pitch, roll;
    double battery_level;
    EnergyState energy_state;
    DroneRole current_role;
    double fitness_score;

    std::vector<Vec3D> predicted_path;
    std::vector<int> neighbour_ids;
    std::vector<double> signal_strength;

    DroneState()
        : yaw(0), pitch(0), roll(0),
        battery_level(100.0),
        energy_state(ENERGY_HIGH),
        current_role(WORKER),
        fitness_score(0.0) {}
};

struct StateRecord {
    double px, py, pz;
    double vx, vy, vz;
    double battery, fitness;
    int role;
};

//Drone Class
class Drone {
    int id_;
    DroneState state_;

    static const int MAX_HISTORY = 100;
    std::vector<StateRecord> history_;

    double max_vel_;
    double max_acc_;
    double comm_range_;
    double sensing_range_;
    double base_pwr_;
    double move_pwr_;
    double comm_pwr_;

public:
    Drone(int id, Vec3D pos)
        : id_(id),
        max_vel_(5.0), max_acc_(2.0),
        comm_range_(70.0),
        base_pwr_(0.08), move_pwr_(0.01), comm_pwr_(0.005)
    {
        state_.position = pos;
    }

    //velocity integration

    void updatePosition(double dt)
    {
        state_.position = state_.position
                        + state_.velocity * dt
                        + state_.acceleration * (0.5 * dt * dt);
        Vec3D nv = state_.velocity + state_.acceleration * dt;
        if(nv.norm() > max_vel_) nv = nv.normalized() * max_vel_;
        state_.velocity = nv;

        if(state_.velocity.norm() > 0.1)
        {
            state_.yaw = atan2(state_.velocity.y, state_.velocity.x);
            double h = sqrt(state_.velocity.x*state_.velocity.x;
                         + state_.velocity.y * state_.velocity.y);
            state_.pitch = atan2(state_.velocity.z, h);
        }

        recordState();
    }

    void setTargetVelocity(const Vec3D& tv)
    {
        Vec3D d = tv;
        if(d.norm() > max_vel_) d = d.normalized() * max_vel_;
        state_.acceleration = (d - state_.velocity) / 0.1;
        if(state_.acceleration.norm() > max_acc_)
            state_.acceleration = state_.acceleration.normalized() * max_acc_;
    }

    //novel:multi_creiteris-fitness
    double calculateFitness(const std::vector<Drone*>& swarm)
    {
        double f = 0.30 * (state_.battery_level / 100.0);

        // Centrality
        Vec3D lc = Vec3D::Zero();
        int   nc = 0;
        for (int i = 0; i < (int)swarm.size(); i++) {
            if (swarm[i]->id_ == id_) continue;
            if (swarm[i]->getPosition().distanceTo(state_.position) < comm_range_) {
                lc += swarm[i]->getPosition();
                nc++;
            }
        }
        if (nc > 0) {
            lc = lc / (double)nc;
            f += 0.25 / (1.0 + lc.distanceTo(state_.position));
        }

        // Comm quality
        if (!state_.signal_strength.empty()) {
            double s = 0;
            for (int i = 0; i < (int)state_.signal_strength.size(); i++)
                s += state_.signal_strength[i];
            f += 0.20 * (s / (double)state_.signal_strength.size());
        }

        // Stability
        f += 0.15 * exp(-state_.velocity.norm() / max_vel_);

        // History
        if (!history_.empty()) {
            int look = (int)history_.size() < 10 ? (int)history_.size() : 10;
            double h  = 0;
            for (int i = 0; i < look; i++)
                h += history_[(int)history_.size()-1-i].fitness;
            f += 0.10 * (h / (double)look);
        }

        state_.fitness_score = f;
        return f;
    }

    //adative role switching
    void updateRole(const std::vector<Drone*>& swarm)
    {
        calculateFitness(swarm);
        double f = state_.fitness_score;
        double b = state_.battery_level;

        if(b < 20.0) { state_.current_role = STANDBY; return; }
        else if(b < 40.0) { state_.current_role = (f > 0.6) ? RELAY : STANDBY; return; }

        int count_higher = 0;
        for(int i = 0;i < (int)swarm.size(); i++)
        {
            if(swarm[i]->getFitness() > f) count_higher++;
        }

        double percentile = 1.0 - ((double)count_higher / (double)swarm.size());

        if      (percentile > 0.80) state_.current_role = LEADER;
        else if (percentile > 0.50) state_.current_role = WORKER;
        else if (percentile > 0.20) state_.current_role = RELAY;
        else                        state_.current_role = SCOUT;
    }   
    
    //predictive trajectory
    void generatePredictedPath(double horizon, double dt)
    {
        state_.predicted_path.clear();
        Vec3D p = state_.position;
        Vec3D v = state_.velocity;
        Vec3D a = state_.acceleration;
        int steps = (int)(horizon / dt);

        for(int i = 0;i < steps; i++)
        {
            p = p + v * dt + a * (0.5 * dt * dt);
            v = v + a * dt;
            if(v.norm() > max_vel_) v = v.normalized() * max_vel_;
            state_.predicted_path.push_back(p);
        }
    }

    //battery drain
    void updateBattery(double dt)
    {
        double drain = base_pwr_ *dt
                    + move_pwr_ * state_.velocity.squaredNorm() * dt
                    + comm_pwr_ * (double)state_.neighbour_ids.size() * dt;
        state_.battery_level -= drain;
        if(state_.battery_level < 0) state_.battery_level = 0;

        if(state_.battery_level < 20) state_.energy_state = ENERGY_CRITICAL;
        else if(state_.battery_level < 40) state_.energy_state = ENERGY_LOW;
        else if(state_.battery_level < 70) state_.energy_state = ENERGY_MODERATE;
        else state_.energy_state = ENERGY_HIGH;
    }
}