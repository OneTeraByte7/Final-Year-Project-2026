// ============================================================
//  DAMES_Swarm.cpp  -  SINGLE FILE, C++98 COMPATIBLE
//  Dynamic Adaptive Multi-tier Evolutionary Swarm
// ============================================================

#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <map>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <climits>
#include <cfloat>

// ============================================================
//  Vec3D  - lightweight 3D vector
// ============================================================
struct Vec3D {
    double x, y, z;

    Vec3D() : x(0), y(0), z(0) {}
    Vec3D(double _x, double _y, double _z) : x(_x), y(_y), z(_z) {}

    static Vec3D Zero() { return Vec3D(0,0,0); }

    Vec3D operator+(const Vec3D& v) const { return Vec3D(x+v.x, y+v.y, z+v.z); }
    Vec3D operator-(const Vec3D& v) const { return Vec3D(x-v.x, y-v.y, z-v.z); }
    Vec3D operator*(double s)        const { return Vec3D(x*s,   y*s,   z*s);   }
    Vec3D operator/(double s)        const { return Vec3D(x/s,   y/s,   z/s);   }

    Vec3D& operator+=(const Vec3D& v){ x+=v.x; y+=v.y; z+=v.z; return *this; }
    Vec3D& operator-=(const Vec3D& v){ x-=v.x; y-=v.y; z-=v.z; return *this; }
    Vec3D& operator*=(double s)      { x*=s;   y*=s;   z*=s;   return *this; }
    Vec3D& operator/=(double s)      { x/=s;   y/=s;   z/=s;   return *this; }

    double norm()        const { return sqrt(x*x + y*y + z*z); }
    double squaredNorm() const { return x*x + y*y + z*z; }

    Vec3D normalized() const {
        double n = norm();
        if (n < 1e-9) return Vec3D::Zero();
        return Vec3D(x/n, y/n, z/n);
    }

    double distanceTo(const Vec3D& v) const {
        return (*this - v).norm();
    }
};

inline Vec3D operator*(double s, const Vec3D& v){
    return Vec3D(v.x*s, v.y*s, v.z*s);
}

// ============================================================
//  Enums
// ============================================================
enum DroneRole   { LEADER=0, SCOUT=1, WORKER=2, RELAY=3, STANDBY=4 };
enum EnergyState { ENERGY_CRITICAL=0, ENERGY_LOW=1, ENERGY_MODERATE=2, ENERGY_HIGH=3 };

// ============================================================
//  DroneState - full state of one drone
// ============================================================
struct DroneState {
    Vec3D position;
    Vec3D velocity;
    Vec3D acceleration;
    double yaw, pitch, roll;
    double      battery_level;
    EnergyState energy_state;
    DroneRole   current_role;
    double      fitness_score;

    std::vector<Vec3D>   predicted_path;
    std::vector<int>     neighbor_ids;
    std::vector<double>  signal_strength;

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
    int    role;
};

// ============================================================
//  Drone class
// ============================================================
class Drone {
    int        id_;
    DroneState state_;

    static const int MAX_HISTORY = 100;
    std::vector<StateRecord> history_;

    double max_vel_;
    double max_acc_;
    double comm_range_;
    double base_pwr_;
    double move_pwr_;
    double comm_pwr_;

public:
    Drone(int id, Vec3D pos)
        : id_(id),
          max_vel_(5.0), max_acc_(2.0),
          comm_range_(65.5),
          base_pwr_(0.08), move_pwr_(0.01), comm_pwr_(0.005)
    {
        state_.position = pos;
    }

    // ---- Velocity Verlet integration ----
    void updatePosition(double dt)
    {
        state_.position = state_.position
                        + state_.velocity     * dt
                        + state_.acceleration * (0.5*dt*dt);

        Vec3D nv = state_.velocity + state_.acceleration * dt;
        if (nv.norm() > max_vel_) nv = nv.normalized() * max_vel_;
        state_.velocity = nv;

        if (state_.velocity.norm() > 0.1) {
            state_.yaw = atan2(state_.velocity.y, state_.velocity.x);
            double h   = sqrt(state_.velocity.x*state_.velocity.x
                            + state_.velocity.y*state_.velocity.y);
            state_.pitch = atan2(state_.velocity.z, h);
        }
        recordState();
    }

    void setTargetVelocity(const Vec3D& tv)
    {
        Vec3D d = tv;
        if (d.norm() > max_vel_) d = d.normalized() * max_vel_;
        state_.acceleration = (d - state_.velocity) / 0.1;
        if (state_.acceleration.norm() > max_acc_)
            state_.acceleration = state_.acceleration.normalized() * max_acc_;
    }

    // ---- Novel: Multi-criteria fitness ----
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

    // ---- Novel: Adaptive role switching ----
    void updateRole(const std::vector<Drone*>& swarm)
	{
	    calculateFitness(swarm);
	    double f = state_.fitness_score;
	    double b = state_.battery_level;
	
	    // Battery-based overrides
	    if      (b < 20.0) { state_.current_role = STANDBY; return; }
	    else if (b < 40.0) { state_.current_role = (f > 0.6) ? RELAY : STANDBY; return; }
	
	    // Calculate fitness percentile among swarm
	    int count_higher = 0;
	    for (int i = 0; i < (int)swarm.size(); i++) {
	        if (swarm[i]->getFitness() > f) count_higher++;
	    }
	    double percentile = 1.0 - ((double)count_higher / (double)swarm.size());
	
	    // Assign role based on percentile
	    if      (percentile > 0.80) state_.current_role = LEADER;   // Top 20%
	    else if (percentile > 0.50) state_.current_role = WORKER;   // 50-80%
	    else if (percentile > 0.20) state_.current_role = RELAY;    // 20-50%
	    else                        state_.current_role = SCOUT;    // Bottom 20%
	}

    // ---- Novel: Predictive trajectory ----
    void generatePredictedPath(double horizon, double dt)
    {
        state_.predicted_path.clear();
        Vec3D p = state_.position;
        Vec3D v = state_.velocity;
        Vec3D a = state_.acceleration;
        int   steps = (int)(horizon / dt);

        for (int i = 0; i < steps; i++) {
            p = p + v*dt + a*(0.5*dt*dt);
            v = v + a*dt;
            if (v.norm() > max_vel_) v = v.normalized() * max_vel_;
            state_.predicted_path.push_back(p);
        }
    }

    // ---- Battery drain ----
    void updateBattery(double dt)
    {
        double drain = base_pwr_ * dt
                     + move_pwr_ * state_.velocity.squaredNorm() * dt
                     + comm_pwr_ * (double)state_.neighbor_ids.size() * dt;
        state_.battery_level -= drain;
        if (state_.battery_level < 0) state_.battery_level = 0;

        if      (state_.battery_level < 20) state_.energy_state = ENERGY_CRITICAL;
        else if (state_.battery_level < 40) state_.energy_state = ENERGY_LOW;
        else if (state_.battery_level < 70) state_.energy_state = ENERGY_MODERATE;
        else                                state_.energy_state = ENERGY_HIGH;
    }

    // ---- Communication ----
    std::vector<int> getNeighbors(const std::vector<Drone*>& swarm)
    {
        state_.neighbor_ids.clear();
        for (int i = 0; i < (int)swarm.size(); i++) {
            if (swarm[i]->id_ == id_) continue;
            if (swarm[i]->getPosition().distanceTo(state_.position) < comm_range_)
                state_.neighbor_ids.push_back(swarm[i]->id_);
        }
        return state_.neighbor_ids;
    }

    void updateSignalStrength(const std::vector<Drone*>& swarm)
    {
        state_.signal_strength.clear();
        for (int i = 0; i < (int)state_.neighbor_ids.size(); i++) {
            int nid = state_.neighbor_ids[i];
            for (int j = 0; j < (int)swarm.size(); j++) {
                if (swarm[j]->id_ == nid) {
                    double r = swarm[j]->getPosition().distanceTo(state_.position)
                             / comm_range_;
                    state_.signal_strength.push_back(1.0 / (1.0 + r*r));
                    break;
                }
            }
        }
    }

    void recordState()
    {
        StateRecord r;
        r.px = state_.position.x; r.py = state_.position.y; r.pz = state_.position.z;
        r.vx = state_.velocity.x; r.vy = state_.velocity.y; r.vz = state_.velocity.z;
        r.battery = state_.battery_level;
        r.fitness  = state_.fitness_score;
        r.role     = (int)state_.current_role;
        history_.push_back(r);
        if ((int)history_.size() > MAX_HISTORY)
            history_.erase(history_.begin());
    }

    // ---- Getters ----
    // Move toward a target position at given speed
    void moveToward(const Vec3D& target, double speed) {
        Vec3D dir = target - state_.position;
        if (dir.norm() > 2.0) setTargetVelocity(dir.normalized() * speed);
        else                  setTargetVelocity(Vec3D::Zero());
    }

    int               getId()       const { return id_; }
    const DroneState& getState()    const { return state_; }
    DroneRole         getRole()     const { return state_.current_role; }
    Vec3D             getPosition() const { return state_.position; }
    Vec3D             getVelocity() const { return state_.velocity; }
    double            getBattery()  const { return state_.battery_level; }
    double            getFitness()  const { return state_.fitness_score; }
    void              setRole(DroneRole r){ state_.current_role = r; }

    const std::vector<StateRecord>& getHistory() const { return history_; }
};

// ============================================================
//  SubSwarm and Task structs
// ============================================================
struct SubSwarm {
    int              leader_id;
    std::vector<int> member_ids;
    Vec3D            formation_center;
    Vec3D            target_position;
    double           cluster_fitness;
    SubSwarm() : leader_id(0), cluster_fitness(0) {}
};

struct Task {
    int    id;
    Vec3D  location;
    double priority;
    double energy_requirement;
    int    assigned_drone_id;
    bool   completed;
    double completion_time;
    Task() : id(0), priority(0), energy_requirement(0),
             assigned_drone_id(-1), completed(false), completion_time(-1) {}
};

// ============================================================
//  Comparators (C++98 - no lambdas allowed)
// ============================================================
static std::vector<Drone*>* g_swarm_ptr = NULL;

bool compareFitnessDesc(int a, int b) {
    return g_swarm_ptr->at(a)->getFitness() > g_swarm_ptr->at(b)->getFitness();
}

bool comparePriorityDesc(const Task& a, const Task& b) {
    return a.priority > b.priority;
}

// ============================================================
//  DAMESAlgorithm - three-layer swarm coordinator
// ============================================================
class DAMESAlgorithm {
    std::vector<Drone*>    swarm_;
    std::map<int,SubSwarm> sub_swarms_;
    std::vector<Task>      tasks_;

    int    num_drones_;
    int    cluster_size_;
    double col_radius_;
    double coh_w_, sep_w_, ali_w_;
    double mutation_rate_;
    int    generation_;

    Vec3D  ws_min_, ws_max_;
    double overall_fitness_;
    std::vector<double> fit_history_;

    // Performance stats
    int    collisions_avoided_;
    int    role_switches_;
    int    tasks_completed_;
    double sim_time_;

public:
    DAMESAlgorithm(int n, Vec3D mn, Vec3D mx)
        : num_drones_(n), cluster_size_(3),
          col_radius_(2.27), coh_w_(0.97), sep_w_(3.51), ali_w_(0.68),
          mutation_rate_(0.05), generation_(0),
          ws_min_(mn), ws_max_(mx), overall_fitness_(0),
          collisions_avoided_(0), role_switches_(0),
          tasks_completed_(0), sim_time_(0)
    {
        srand((unsigned int)time(NULL));
        for (int i = 0; i < n; i++) {
            double rx = mn.x + (mx.x-mn.x)*(rand()/(double)RAND_MAX);
            double ry = mn.y + (mx.y-mn.y)*(rand()/(double)RAND_MAX);
            double rz = mn.z + (mx.z-mn.z)*(rand()/(double)RAND_MAX);
            swarm_.push_back(new Drone(i, Vec3D(rx,ry,rz)));
        }
    }

    ~DAMESAlgorithm() {
        for (int i = 0; i < (int)swarm_.size(); i++) delete swarm_[i];
        swarm_.clear();
    }

    // ======================================================
    // LAYER 1 - MACRO
    // ======================================================

    void formSubSwarms()
    {
        sub_swarms_.clear();
        int nc = num_drones_ / cluster_size_;
        if (nc < 1) nc = 1;

        // Sort indices by fitness desc using global pointer (C++98 compatible)
        std::vector<int> idx;
        for (int i = 0; i < (int)swarm_.size(); i++) idx.push_back(i);
        g_swarm_ptr = &swarm_;
        std::sort(idx.begin(), idx.end(), compareFitnessDesc);

        for (int c = 0; c < nc && c < (int)idx.size(); c++) {
            SubSwarm ss;
            ss.leader_id        = idx[c];
            ss.formation_center = swarm_[idx[c]]->getPosition();
            sub_swarms_[c]      = ss;
        }

        // K-means (10 iterations)
        for (int it = 0; it < 10; it++) {
            for (std::map<int,SubSwarm>::iterator it2 = sub_swarms_.begin();
                 it2 != sub_swarms_.end(); ++it2)
                it2->second.member_ids.clear();

            for (int i = 0; i < (int)swarm_.size(); i++) {
                double best_d = DBL_MAX;
                int    best_c = 0;
                for (std::map<int,SubSwarm>::iterator it2 = sub_swarms_.begin();
                     it2 != sub_swarms_.end(); ++it2) {
                    double d = swarm_[i]->getPosition()
                                   .distanceTo(it2->second.formation_center);
                    if (d < best_d) { best_d = d; best_c = it2->first; }
                }
                sub_swarms_[best_c].member_ids.push_back(i);
            }

            for (std::map<int,SubSwarm>::iterator it2 = sub_swarms_.begin();
                 it2 != sub_swarms_.end(); ++it2) {
                if (it2->second.member_ids.empty()) continue;
                Vec3D c = Vec3D::Zero();
                for (int k = 0; k < (int)it2->second.member_ids.size(); k++)
                    c += swarm_[it2->second.member_ids[k]]->getPosition();
                it2->second.formation_center =
                    c / (double)it2->second.member_ids.size();
            }
        }

        for (std::map<int,SubSwarm>::iterator it2 = sub_swarms_.begin();
             it2 != sub_swarms_.end(); ++it2) {
            double f = 0;
            for (int k = 0; k < (int)it2->second.member_ids.size(); k++)
                f += swarm_[it2->second.member_ids[k]]->getFitness();
            if (!it2->second.member_ids.empty())
                it2->second.cluster_fitness =
                    f / (double)it2->second.member_ids.size();
        }
    }

    void allocateTasks(std::vector<Task>& tasks)
    {
        tasks_ = tasks;
        std::sort(tasks_.begin(), tasks_.end(), comparePriorityDesc);

        int N = (int)swarm_.size();
        std::vector<bool> asgn(N, false);

        for (int j = 0; j < (int)tasks_.size(); j++) {
            double best_cost = DBL_MAX;
            int    best_i    = -1;
            for (int i = 0; i < N; i++) {
                if (asgn[i]) continue;
                if (swarm_[i]->getBattery() < tasks_[j].energy_requirement) continue;
                double dist = swarm_[i]->getPosition().distanceTo(tasks_[j].location);
                double cost = dist * (1.0 + 1.0/(swarm_[i]->getBattery()+1.0))
                                   * (1.0/(tasks_[j].priority+0.1));
                if (cost < best_cost) { best_cost = cost; best_i = i; }
            }
            if (best_i != -1) {
                tasks_[j].assigned_drone_id = best_i;
                asgn[best_i] = true;
            }
        }
    }

    double calculateGlobalFitness()
    {
        double af = 0;
        for (int i = 0; i < (int)swarm_.size(); i++) af += swarm_[i]->getFitness();
        af /= (double)swarm_.size();

        Vec3D cen = Vec3D::Zero();
        for (int i = 0; i < (int)swarm_.size(); i++) cen += swarm_[i]->getPosition();
        cen = cen / (double)swarm_.size();

        double ad = 0;
        for (int i = 0; i < (int)swarm_.size(); i++)
            ad += swarm_[i]->getPosition().distanceTo(cen);
        ad /= (double)swarm_.size();

        int done = 0;
        for (int i = 0; i < (int)tasks_.size(); i++) if (tasks_[i].completed) done++;
        double tr = tasks_.empty() ? 0 : (double)done / (double)tasks_.size();

        overall_fitness_ = (af + 1.0/(1.0+ad) + tr) / 3.0;
        fit_history_.push_back(overall_fitness_);
        return overall_fitness_;
    }

    // ======================================================
    // LAYER 2 - MESO
    // ======================================================

    void electLeaders()
    {
        for (std::map<int,SubSwarm>::iterator it = sub_swarms_.begin();
             it != sub_swarms_.end(); ++it)
        {
            SubSwarm& ss = it->second;
            if (ss.member_ids.empty()) continue;

            int    best = ss.member_ids[0];
            double bs   = -1;

            for (int k = 0; k < (int)ss.member_ids.size(); k++) {
                Drone* d = swarm_[ss.member_ids[k]];
                double cen = 1.0 / (1.0 + d->getPosition()
                                             .distanceTo(ss.formation_center));
                double bat = d->getBattery() / 100.0;
                double sig = 0;
                const std::vector<double>& sigs = d->getState().signal_strength;
                if (!sigs.empty()) {
                    for (int s = 0; s < (int)sigs.size(); s++) sig += sigs[s];
                    sig /= (double)sigs.size();
                }
                double stb = exp(-d->getVelocity().norm());
                double sc  = 0.4*cen + 0.3*bat + 0.2*sig + 0.1*stb;
                if (sc > bs) { bs = sc; best = ss.member_ids[k]; }
            }
            ss.leader_id = best;
            swarm_[best]->setRole(LEADER);
        }
    }

    void maintainFormations(double /*dt*/)
    {
        for (int i = 0; i < (int)swarm_.size(); i++) {
            Vec3D coh = Vec3D::Zero();
            Vec3D sep = Vec3D::Zero();
            Vec3D ali = Vec3D::Zero();
            int   nc  = 0;

            for (int j = 0; j < (int)swarm_.size(); j++) {
                if (i == j) continue;
                double d = swarm_[i]->getPosition()
                               .distanceTo(swarm_[j]->getPosition());
                if (d < 20.0) {
                    coh += swarm_[j]->getPosition();
                    ali += swarm_[j]->getVelocity();
                    nc++;
                }
                if (d < col_radius_ && d > 0.01) {
                    Vec3D df = swarm_[i]->getPosition() - swarm_[j]->getPosition();
                    sep += df / (d*d);
                }
            }
            if (nc > 0) {
                coh = coh/(double)nc - swarm_[i]->getPosition();
                ali = ali/(double)nc - swarm_[i]->getVelocity();
            }
            double sw = sep_w_ * (1.0 + swarm_[i]->getVelocity().norm()/10.0);
            swarm_[i]->setTargetVelocity(coh*coh_w_ + sep*sw + ali*ali_w_);
        }
    }

    void coordinateSubSwarms()
    {
        for (std::map<int,SubSwarm>::iterator it1 = sub_swarms_.begin();
             it1 != sub_swarms_.end(); ++it1)
        for (std::map<int,SubSwarm>::iterator it2 = sub_swarms_.begin();
             it2 != sub_swarms_.end(); ++it2)
        {
            if (it1->first >= it2->first) continue;
            Vec3D df = it1->second.formation_center - it2->second.formation_center;
            double d = df.norm();
            if (d < 15.0 && d > 0.01) {
                Vec3D push = df.normalized() * (15.0-d) * 0.5;
                it1->second.target_position += push;
                it2->second.target_position -= push;
            }
        }
    }

    // ======================================================
    // LAYER 3 - MICRO
    // ======================================================

    bool predictCollision(Drone* a, Drone* b)
    {
        const std::vector<Vec3D>& pa = a->getState().predicted_path;
        const std::vector<Vec3D>& pb = b->getState().predicted_path;
        int n = (int)(pa.size() < pb.size() ? pa.size() : pb.size());
        for (int k = 0; k < n; k++)
            if (pa[k].distanceTo(pb[k]) < col_radius_) return true;
        return false;
    }

    void avoidCollisions()
    {
        for (int i = 0; i < (int)swarm_.size(); i++)
            swarm_[i]->generatePredictedPath(2.0, 0.1);

        for (int i = 0; i < (int)swarm_.size(); i++)
        for (int j = i+1; j < (int)swarm_.size(); j++)
        {
            if (predictCollision(swarm_[i], swarm_[j])) {
                collisions_avoided_++;
                Vec3D df = swarm_[i]->getPosition() - swarm_[j]->getPosition();
                double d = df.norm();
                if (d > 0.01) {
                    Vec3D push = df.normalized() * 2.0;
                    swarm_[i]->setTargetVelocity(swarm_[i]->getVelocity() + push);
                    swarm_[j]->setTargetVelocity(swarm_[j]->getVelocity() - push);
                }
            }
        }
    }

    void executeDroneBehaviors(double dt)
    {
        for (int i = 0; i < (int)swarm_.size(); i++) {
            swarm_[i]->getNeighbors(swarm_);
            swarm_[i]->updateSignalStrength(swarm_);
            DroneRole old_role = swarm_[i]->getRole();
            swarm_[i]->updateRole(swarm_);
            if (swarm_[i]->getRole() != old_role) role_switches_++;

            // WORKERS and LEADERS fly toward their assigned task
            DroneRole role = swarm_[i]->getRole();
            if (role == WORKER || role == LEADER) {
                for (int j = 0; j < (int)tasks_.size(); j++) {
                    if (tasks_[j].assigned_drone_id == i && !tasks_[j].completed) {
                        swarm_[i]->moveToward(tasks_[j].location, 4.0);
                        // Task complete when drone arrives within 7m
                        if (swarm_[i]->getPosition().distanceTo(tasks_[j].location) < 7.0) {
                            tasks_[j].completed = true;
                            tasks_[j].completion_time = sim_time_;
                            tasks_completed_++;
                        }
                        break;
                    }
                }
            }

            if (swarm_[i]->getRole() == STANDBY)
                swarm_[i]->setTargetVelocity(Vec3D::Zero());

            swarm_[i]->updateBattery(dt);
        }
    }

    void manageEnergyDistribution()
    {
        std::vector<int> lo, hi;
        for (int i = 0; i < (int)swarm_.size(); i++) {
            double b = swarm_[i]->getBattery();
            if (b < 30.0 && swarm_[i]->getRole() != STANDBY) lo.push_back(i);
            else if (b > 70.0) hi.push_back(i);
        }
        int n = (int)(lo.size() < hi.size() ? lo.size() : hi.size());
        for (int k = 0; k < n; k++) {
            DroneRole tmp = swarm_[lo[k]]->getRole();
            swarm_[lo[k]]->setRole(swarm_[hi[k]]->getRole());
            swarm_[hi[k]]->setRole(tmp);
            role_switches_++;
        }
    }

    // ======================================================
    // CORE update tick
    // ======================================================

    void update(double dt)
    {
        sim_time_ += dt;
        formSubSwarms();
        calculateGlobalFitness();
        electLeaders();
        maintainFormations(dt);
        coordinateSubSwarms();
        executeDroneBehaviors(dt);
        avoidCollisions();
        manageEnergyDistribution();
        for (int i = 0; i < (int)swarm_.size(); i++)
            swarm_[i]->updatePosition(dt);
        generation_++;
        if (generation_ % 100 == 0) evolveParameters();
    }

    void evolveParameters()
    {
        if ((int)fit_history_.size() < 2) return;
        double prev = fit_history_[fit_history_.size()-2];
        double curr = fit_history_[fit_history_.size()-1];
        mutation_rate_ *= (curr > prev) ? 0.95 : 1.05;
        if (mutation_rate_ < 0.01) mutation_rate_ = 0.01;
        if (mutation_rate_ > 0.20) mutation_rate_ = 0.20;
    }

    void addTask(const Task& t) { tasks_.push_back(t); }

    double getOverallFitness()    const { return overall_fitness_; }
    double getMutationRate()      const { return mutation_rate_; }
    int    getCollisionsAvoided() const { return collisions_avoided_; }
    int    getRoleSwitches()      const { return role_switches_; }
    int    getTasksCompleted()    const { return tasks_completed_; }
    int    getTotalTasks()        const { return (int)tasks_.size(); }

    const std::vector<Drone*>&    getSwarm()     const { return swarm_; }
    const std::map<int,SubSwarm>& getSubSwarms() const { return sub_swarms_; }
    const std::vector<Task>&      getTasks()     const { return tasks_; }

    std::vector<std::vector<double> > exportTrainingData() const
    {
        std::vector<std::vector<double> > data;
        for (int i = 0; i < (int)swarm_.size(); i++) {
            const std::vector<StateRecord>& hist = swarm_[i]->getHistory();
            for (int j = 0; j < (int)hist.size(); j++) {
                std::vector<double> row;
                row.push_back(hist[j].px); row.push_back(hist[j].py);
                row.push_back(hist[j].pz); row.push_back(hist[j].vx);
                row.push_back(hist[j].vy); row.push_back(hist[j].vz);
                row.push_back(hist[j].battery);
                row.push_back(hist[j].fitness);
                row.push_back((double)hist[j].role);
                data.push_back(row);
            }
        }
        return data;
    }
};

// ============================================================
//  main
// ============================================================

void printBar(const char* name, int count, int total, char sym)
{
    int bar = (total > 0) ? (count * 20 / total) : 0;
    std::cout << std::left << std::setw(9) << name << " |";
    for (int i = 0; i < bar; i++) std::cout << sym;
    for (int i = bar; i < 20; i++) std::cout << ' ';
    std::cout << "| " << count << "\n";
}

void writeRealtimePositions(const DAMESAlgorithm& dames, double sim_time)
{
    // Write positions for real-time Python visualization
    static double last_write_time = -1.0;
    if (sim_time - last_write_time < 0.5) return;  // Update every 0.5s
    last_write_time = sim_time;
    
    std::ofstream rtf("F:/BTech Project/Shared/realtime_positions.txt");
    if (!rtf.is_open()) return;
    
    const std::vector<Drone*>& sw = dames.getSwarm();
    
    // Calculate battery
    double ab = 0;
    for (int i = 0; i < (int)sw.size(); i++) ab += sw[i]->getBattery();
    ab /= (double)sw.size();
    
    // Header: time,fitness,battery,tasks,collisions
    rtf << std::fixed << std::setprecision(2) << sim_time << ","
        << std::setprecision(4) << dames.getOverallFitness() << ","
        << std::setprecision(1) << ab << ","
        << dames.getTasksCompleted() << ","
        << dames.getCollisionsAvoided() << "\n";
    
    // Drone positions: id,x,y,z,role
    for (int i = 0; i < (int)sw.size(); i++) {
        Vec3D pos = sw[i]->getPosition();
        rtf << sw[i]->getId() << ","
            << std::setprecision(2) << pos.x << ","
            << pos.y << "," << pos.z << ","
            << (int)sw[i]->getRole() << "\n";
    }
    rtf.close();
}

int main()
{
    std::cout << "==============================================\n";
    std::cout << "  DAMES: Dynamic Adaptive Multi-tier         \n";
    std::cout << "         Evolutionary Swarm  v2.0            \n";
    std::cout << "  BTech CSE - Final Year Project             \n";
    std::cout << "==============================================\n\n";

    const int    N        = 39;
    const double SIM_TIME = 60.0;
    const double DT       = 0.1;
    const int    N_TASKS  = 8;

    std::cout << "Config: " << N << " drones | "
              << N_TASKS << " tasks | "
              << (int)SIM_TIME << "s simulation\n\n";

    DAMESAlgorithm dames(N, Vec3D(-80,-80,0), Vec3D(80,80,40));

    // Fixed task positions spread across workspace
    double tx[] = {-70,-40,-10, 20, 55, 70,-55, 30};
    double ty[] = {-60,-20, 55, 75,-70, 15, 40,-45};
    double tz[] = { 10, 25,  5, 15, 30,  8, 20, 10};

    std::vector<Task> tasks;
    for (int i = 0; i < N_TASKS; i++) {
        Task t;
        t.id = i;
        t.location = Vec3D(tx[i], ty[i], tz[i]);
        t.priority = (double)(N_TASKS - i) / (double)N_TASKS;
        t.energy_requirement = 15.0;
        tasks.push_back(t);
    }
    dames.allocateTasks(tasks);

    // Print task list
    std::cout << "--- Task Assignments ---\n";
    const std::vector<Task>& tlist = dames.getTasks();
    for (int i = 0; i < (int)tlist.size(); i++) {
        std::cout << "Task " << tlist[i].id
                  << " (Priority " << std::fixed << std::setprecision(2)
                  << tlist[i].priority << ")"
                  << " -> Drone " << tlist[i].assigned_drone_id
                  << " at (" << (int)tlist[i].location.x
                  << "," << (int)tlist[i].location.y
                  << "," << (int)tlist[i].location.z << ")\n";
    }

    // CSV file
    std::ofstream csv("F:/BTech Project/Python_ml/data/simulation_results.csv");
    csv << "time,fitness,avg_battery,leaders,workers,scouts,relays,standby,"
        << "tasks_done,collisions_avoided,role_switches\n";

    // Console table header
    std::cout << "\n";
    std::cout << std::string(76,'=') << "\n";
    std::cout << std::left
              << std::setw(7)  << "Time"
              << std::setw(9)  << "Fitness"
              << std::setw(9)  << "Bat(%)"
              << std::setw(8)  << "Leader"
              << std::setw(8)  << "Worker"
              << std::setw(8)  << "Scout"
              << std::setw(8)  << "Relay"
              << std::setw(10) << "Tasks"
              << std::setw(8)  << "ColAvd"
              << "\n" << std::string(76,'-') << "\n";

    clock_t start    = clock();
    int num_steps    = (int)(SIM_TIME / DT);
    int print_every  = 50;   // print every 5 seconds

    for (int step = 0; step < num_steps; step++) {
        dames.update(DT);
        
        writeRealtimePositions(dames, step * DT);

        const std::vector<Drone*>& sw = dames.getSwarm();
        double ab = 0;
        int nl=0, nw=0, ns=0, nr=0, nst=0;
        for (int i = 0; i < (int)sw.size(); i++) {
            ab += sw[i]->getBattery();
            DroneRole r = sw[i]->getRole();
            if      (r == LEADER)  nl++;
            else if (r == WORKER)  nw++;
            else if (r == SCOUT)   ns++;
            else if (r == RELAY)   nr++;
            else if (r == STANDBY) nst++;
        }
        ab /= (double)sw.size();
        double t = step * DT;

        csv << std::fixed << std::setprecision(3)
            << t << "," << dames.getOverallFitness() << "," << ab << ","
            << nl << "," << nw << "," << ns << "," << nr << "," << nst << ","
            << dames.getTasksCompleted() << ","
            << dames.getCollisionsAvoided() << ","
            << dames.getRoleSwitches() << "\n";

        if (step % print_every == 0) {
            std::cout << std::fixed
                      << std::setprecision(0) << std::setw(7) << t
                      << std::setprecision(3) << std::setw(9) << dames.getOverallFitness()
                      << std::setprecision(1) << std::setw(9) << ab
                      << std::setw(8) << nl
                      << std::setw(8) << nw
                      << std::setw(8) << ns
                      << std::setw(8) << nr
                      << std::setw(5) << dames.getTasksCompleted()
                      << " /" << std::setw(2) << N_TASKS
                      << std::setw(8) << dames.getCollisionsAvoided()
                      << "\n";
        }
    }

    csv.close();
    double elapsed = (double)(clock()-start) / CLOCKS_PER_SEC;

    // =====================================================
    // FINAL REPORT
    // =====================================================
    std::cout << std::string(76,'=') << "\n";
    std::cout << "Simulation done in " << std::fixed << std::setprecision(2)
              << elapsed << "s\n\n";

    std::cout << "============ PERFORMANCE RESULTS ============\n";
    std::cout << "Global Fitness        : " << std::setprecision(4)
              << dames.getOverallFitness() << "\n";
    std::cout << "Tasks Completed       : " << dames.getTasksCompleted()
              << " / " << N_TASKS << "\n";
    std::cout << "Collisions Avoided    : " << dames.getCollisionsAvoided() << "\n";
    std::cout << "Total Role Switches   : " << dames.getRoleSwitches() << "\n";
    std::cout << "Final Mutation Rate   : " << std::setprecision(4)
              << dames.getMutationRate() << "\n";

    const std::vector<Drone*>& sw = dames.getSwarm();
    double ab=0; int nl=0,nw=0,ns=0,nr=0,nst=0;
    for (int i=0;i<(int)sw.size();i++){
        ab+=sw[i]->getBattery();
        DroneRole r=sw[i]->getRole();
        if(r==LEADER)nl++;else if(r==WORKER)nw++;
        else if(r==SCOUT)ns++;else if(r==RELAY)nr++;else nst++;
    }
    ab/=(double)sw.size();
    std::cout << "Avg Battery Remaining : " << std::setprecision(1) << ab << "%\n";

    std::cout << "\n--- Final Role Distribution ---\n";
    printBar("LEADER",  nl,  N, '#');
    printBar("WORKER",  nw,  N, '=');
    printBar("SCOUT",   ns,  N, '-');
    printBar("RELAY",   nr,  N, '~');
    printBar("STANDBY", nst, N, '.');

    std::cout << "\n--- Sub-Swarm Summary ---\n";
    const std::map<int,SubSwarm>& ssmap = dames.getSubSwarms();
    for (std::map<int,SubSwarm>::const_iterator it = ssmap.begin();
         it != ssmap.end(); ++it)
    {
        std::cout << "Cluster " << it->first
                  << " | Leader: Drone " << std::setw(2) << it->second.leader_id
                  << " | Size: "    << std::setw(2) << it->second.member_ids.size()
                  << " | Fitness: " << std::setprecision(4)
                  << it->second.cluster_fitness << "\n";
    }

    std::cout << "\n--- Task Completion Report ---\n";
    const std::vector<Task>& tf = dames.getTasks();
    for (int i = 0; i < (int)tf.size(); i++) {
        std::cout << "Task " << tf[i].id
                  << " (Pri:" << std::setprecision(2) << tf[i].priority << ") ";
        if (tf[i].completed)
            std::cout << "[DONE at t=" << std::setprecision(1)
                      << tf[i].completion_time << "s]";
        else
            std::cout << "[PENDING - Drone " << tf[i].assigned_drone_id << "]";
        std::cout << "\n";
    }

    // Save CSVs
    std::cout << "\nSaved: F:/BTech Project/Python_ml/data/simulation_results.csv\n";

    std::vector<std::vector<double> > ml = dames.exportTrainingData();
    std::ofstream mf("F:/BTech Project/Python_ml/data/ml_training_data.csv");
    mf << "pos_x,pos_y,pos_z,vel_x,vel_y,vel_z,battery,fitness,role\n";
    for (int i = 0; i < (int)ml.size(); i++) {
        for (int j = 0; j < (int)ml[i].size(); j++) {
            mf << ml[i][j];
            if (j < (int)ml[i].size()-1) mf << ",";
        }
        mf << "\n";
    }
    mf.close();
    std::cout << "Saved: F:/BTech Project/Python_ml/data/ml_training_data.csv (" << ml.size() << " rows)\n";

    std::cout << "\n--- Novel Features Summary ---\n";
    std::cout << "[1] Triple-layer Macro/Meso/Micro architecture\n";
    std::cout << "[2] Fitness-based role switching  -> "
              << dames.getRoleSwitches() << " switches\n";
    std::cout << "[3] Predictive collision avoidance -> "
              << dames.getCollisionsAvoided() << " avoided\n";
    std::cout << "[4] Energy-aware task allocation  -> "
              << dames.getTasksCompleted() << "/" << N_TASKS << " completed\n";
    std::cout << "[5] Self-adaptive evolution       -> mutation rate="
              << std::setprecision(4) << dames.getMutationRate() << "\n";
	
	std::cout<<"Algorithm performed and executed successfully!!";
    return 0;
}
