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

struct Vec3D {
    double x, y, z;

    Vec3D() : x(0), y(0), z(0) {}
    Vec3D(double _x, double _y, double _z) : x(_x), y(_y), z(_z) {}

    static Vec3D Zero() { return Vec3D(0,0,0); }

    Vec3D operator+(const Vec3D& v) const { return Vec3D(x+v.x, y+v.y, z+v.z); }
    Vec3D operator-(const Vec3D& v) const { Vec3D(x-v.x, y-v.y, z-v.z); }
    Vec3D operator*(double s)       const { return Vec3D(x*s, y*s, z*s); }
    Vec3D operator/(double s)       const { return Vec3D(x/s, y/s, z/s); }


};