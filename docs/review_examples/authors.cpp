// Line-driven access to the authors' own classes, without torch or cxxopts.
// It only calls their code: GoRight, GoRightUncertain, TileCodingQFunction and QLearner.
// States are: position light1 light2 status(0,5,10) [previous status].
#include "GoRight.hpp"
#include "QLearner.hpp"
#include "TileCodingQFunction.hpp"

#include <iostream>
#include <limits>
#include <sstream>

using namespace std;

struct Agent : QLearner {
   using QLearner::QLearner;
   using QLearner::greedy;
};

Params makeParams(double alpha, double tau, long long horizon, double discount) {
   Params p;
   p.setInt("gor_num_ind", 2);
   p.setInt("gor_length", 10);
   p.setFloat("gor_prize_mult", 1);
   p.setFloat("step_size", alpha);
   p.setFloat("temperature", tau);
   p.setFloat("decay", 1);
   p.setFloat("discount", discount);
   p.setInt("horizon", horizon);
   p.setInt("num_samples", 1);
   for (auto name : {"directional_range", "reject_overlap", "use_variance"}) p.setInt(name, 0);
   return p;
}

// Same table as src/planning.cpp:435-454.
QFunction* makeQ(RNG& rng) {
   return new TileCodingQFunction({{-0.5, 10.5}, {-0.25, 1.25}, {-0.25, 1.25}, {-2.5, 12.5}}, {11, 2, 2, 3}, 1, 2, rng);
}

template <class T> T get(istream& in) { T x; in >> x; return x; }
State getState(istream& in, int n) { State s; while (n--) s.push_back(get<float>(in)); return s; }
StateBound getBox(istream& in) {
   StateBound b;
   for (int i = 0; i < 4; ++i) { float lo = get<float>(in); b.push_back({lo, get<float>(in)}); }
   return b;
}
vector<act_t> getActions(istream& in) { vector<act_t> a; size_t x; while (in >> x) a.push_back(x); return a; }

// The Go-Right part of the main loop in src/planning.cpp:573-747. Prints the mean of the
// discounted evaluation return over the last 100 episodes.
double train(const string& planner, double alpha, double tau, long long horizon, double discount, unsigned seed) {
   Params params = makeParams(alpha, tau, horizon, discount);
   RNG init(seed), rng(init.randomInt());
   GoRight env(params);
   GoRightUncertain model(init, params);
   Agent agent(makeQ(init), 2, init, params);
   double total = 0;
   for (int ep = 0; ep < 600; ++ep) {
      for (int eval = 0; eval < 2; ++eval) {
         float prev = int(rng.randomFloat()*3)*5, stat = int(rng.randomFloat()*3)*5;
         State s{0, 0, 0, stat, prev};
         Trajectory traj(s);
         double ret = 0, disc = 1;
         for (int t = 0; t < 500; ++t) {
            act_t a = eval ? agent.getGreedyAction(s) : act_t(rng.randomFloat()*2);
            State next;
            env.getStatePrediction(s, a, next);
            float r = env.getRewardPrediction(s, a);
            ret += disc*r;
            disc *= discount;
            if (!eval) {
               traj.addStep(a, r, next, false);
               QLearner::Measurements m;
               if (planner == "Q") agent.qUpdate(traj, t);
               else if (planner == "P") agent.mveUpdate(traj, t, &env, m);
               else if (planner == "IE") agent.mveUpdate(traj, t, &model, m);
               else if (planner == "IS") agent.monteCarloSMVEUpdate(traj, t, &model, m);
               else agent.targetRangeSMVEUpdate(traj, t, &model, m);
            }
            s = next;
         }
         if (eval && ep >= 500) total += ret/100;
      }
   }
   return total;
}

int main() {
   Params params = makeParams(0.1, 1, 5, 0.9);
   RNG rng(1);
   GoRight env(params);
   GoRightUncertain model(rng, params);
   QFunction* q = makeQ(rng);
   Agent agent(q, 2, rng, params);

   string line;
   while (getline(cin, line)) {
      istringstream in(line);
      string cmd = get<string>(in);
      if (cmd == "step") {            // step <state with previous status> <action>
         State s = getState(in, 5), next;
         act_t a = get<size_t>(in);
         env.getStatePrediction(s, a, next);
         for (auto d : next) cout << d << " ";
         cout << env.getRewardPrediction(s, a);
      } else if (cmd == "mean") {     // mean <state> <action>
         State s = getState(in, 4), next;
         act_t a = get<size_t>(in);
         model.getStatePrediction(s, a, next);
         for (auto d : next) cout << d << " ";
         cout << model.getRewardPrediction(s, a);
      } else if (cmd == "sample") {   // sample <state> <action>
         State s = getState(in, 4), next;
         model.getStatePredSample(s, get<size_t>(in), next);
         for (auto d : next) cout << d << " ";
      } else if (cmd == "box") {      // box <low high per dimension> <actions>
         StateBound b = getBox(in), next;
         vector<act_t> a = getActions(in);
         Bound r;
         model.getStateBounds(b, a, next);
         model.getRewardBounds(b, a, r);
         for (auto d : next) cout << d.lower << " " << d.upper << " ";
         cout << r.lower << " " << r.upper;
      } else if (cmd == "setq") {     // setq <state> <action> <value>
         State s = getState(in, 4);
         act_t a = get<size_t>(in);
         q->updateQ(s, a, get<float>(in) - q->getQ(s, a));
      } else if (cmd == "greedy") {   // greedy <low high per dimension>
         vector<act_t> a;
         Bound v = agent.greedy(getBox(in), a);
         cout << v.lower << " " << v.upper << " actions";
         for (auto x : a) cout << " " << x;
      } else if (cmd == "update") {   // update <horizon> <tau> <state> <action> <reward> <next state>
         params.setInt("horizon", get<int>(in));
         params.setFloat("temperature", get<double>(in));
         State s = getState(in, 4);
         act_t a = get<size_t>(in);
         float r = get<float>(in);
         Trajectory traj(s);
         traj.addStep(a, r, getState(in, 4));
         QLearner::Measurements m;
         agent.targetRangeSMVEUpdate(traj, 0, &model, m);
         cout << "targets";
         for (auto x : m.targets) cout << " " << x;
         cout << " uncertainties";
         for (auto x : m.uncertainties) cout << " " << x;
         cout << " q " << q->getQ(s, a);
      } else if (cmd == "train") {    // train <planner> <alpha> <tau> <horizon> <discount> <seed>
         string planner = get<string>(in);
         double alpha = get<double>(in);
         string t = get<string>(in);
         double tau = t == "inf" ? numeric_limits<double>::infinity() : stod(t);
         long long h = get<long long>(in);
         double g = get<double>(in);
         cout << train(planner, alpha, tau, h, g, get<unsigned>(in));
      }
      cout << endl;
   }
}
