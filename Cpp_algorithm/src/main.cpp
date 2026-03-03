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