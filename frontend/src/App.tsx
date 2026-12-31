import React, { useEffect, useState } from "react";
import { Sprout, Upload, CloudSun, IndianRupee, LogOut, PlusCircle } from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { apiRequest } from "./api";

type Farm = {
  id: number; name: string; state: string; district: string;
  acreage: number; soil_type: string; irrigation_type: string;
};

export default function App() {
  const [token, setToken] = useState<string | null>(localStorage.getItem("token"));
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [authForm, setAuthForm] = useState({ full_name: "", email: "", password: "" });
  const [error, setError] = useState("");

  const [farms, setFarms] = useState<Farm[]>([]);
  const [selectedFarmId, setSelectedFarmId] = useState<number | null>(null);
  const [newFarm, setNewFarm] = useState({
    name: "", state: "Maharashtra", district: "Pune",
    latitude: 18.52, longitude: 73.85, acreage: 2.5,
    soil_type: "Black", irrigation_type: "Borewell",
  });

  const [soil, setSoil] = useState({ nitrogen: 80, phosphorus: 45, potassium: 40, ph: 6.5, ec: 0.5, organic_carbon: 0.6 });
  const [season, setSeason] = useState("Kharif");
  const [recResult, setRecResult] = useState<any>(null);
  const [finance, setFinance] = useState<any>(null);
  const [expenseForm, setExpenseForm] = useState({ category: "Seeds", amount_inr: 2500, revenue_inr: 0, notes: "" });
  const [busy, setBusy] = useState(false);

  useEffect(() => { if (token) loadFarms(); }, [token]);
  useEffect(() => { if (selectedFarmId) loadFinance(selectedFarmId); }, [selectedFarmId]);

  async function loadFarms() {
    try {
      const list = await apiRequest("/api/farms");
      setFarms(list);
      if (list.length > 0 && !selectedFarmId) setSelectedFarmId(list[0].id);
    } catch (e: any) { setError(e.message); }
  }

  async function loadFinance(farmId: number) {
    try { setFinance(await apiRequest(`/api/finance/${farmId}`)); } catch {}
  }

  async function handleAuth(e: React.FormEvent) {
    e.preventDefault(); setError("");
    try {
      const endpoint = authMode === "login" ? "/api/auth/login" : "/api/auth/register";
      const res = await apiRequest(endpoint, { method: "POST", body: JSON.stringify(authForm) });
      localStorage.setItem("token", res.access_token);
      setToken(res.access_token);
    } catch (e: any) { setError(e.message); }
  }

  async function handleCreateFarm(e: React.FormEvent) {
    e.preventDefault();
    try {
      const created = await apiRequest("/api/farms", { method: "POST", body: JSON.stringify(newFarm) });
      setFarms([...farms, created]);
      setSelectedFarmId(created.id);
      setNewFarm({ ...newFarm, name: "" });
    } catch (e: any) { setError(e.message); }
  }

  async function handleOcrUpload(e: React.ChangeEvent<HTMLInputElement>) {
    if (!e.target.files?.[0] || !selectedFarmId) return;
    setBusy(true); setError("");
    try {
      const fd = new FormData();
      fd.append("file", e.target.files[0]);
      const res = await apiRequest(`/api/farms/${selectedFarmId}/soil-ocr`, { method: "POST", body: fd });
      const ext = res.extracted;
      setSoil({
        nitrogen: ext.nitrogen ?? soil.nitrogen,
        phosphorus: ext.phosphorus ?? soil.phosphorus,
        potassium: ext.potassium ?? soil.potassium,
        ph: ext.ph ?? soil.ph,
        ec: ext.ec ?? soil.ec,
        organic_carbon: ext.organic_carbon ?? soil.organic_carbon,
      });
    } catch (e: any) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function handleSaveSoilAndRecommend() {
    if (!selectedFarmId) return;
    setBusy(true); setError("");
    try {
      await apiRequest(`/api/farms/${selectedFarmId}/soil-reports`, { method: "POST", body: JSON.stringify(soil) });
      const rec = await apiRequest(`/api/recommend/${selectedFarmId}`, { method: "POST", body: JSON.stringify({ season }) });
      setRecResult(rec);
    } catch (e: any) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function handleAddExpense(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedFarmId) return;
    try {
      await apiRequest(`/api/finance/${selectedFarmId}`, { method: "POST", body: JSON.stringify(expenseForm) });
      await loadFinance(selectedFarmId);
      setExpenseForm({ category: "Seeds", amount_inr: 0, revenue_inr: 0, notes: "" });
    } catch (e: any) { setError(e.message); }
  }

  if (!token) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-emerald-50 to-green-100 p-4">
        <form onSubmit={handleAuth} className="bg-white p-8 rounded-2xl shadow-lg w-full max-w-md space-y-4">
          <div className="flex items-center gap-2 text-emerald-700 font-bold text-2xl"><Sprout /> Annadata Pro</div>
          <p className="text-sm text-slate-500">Deep Learning Crop Advisor & Farm Manager</p>
          {error && <div className="p-2 bg-red-50 text-red-700 rounded text-sm">{error}</div>}
          {authMode === "register" && (
            <input className="w-full border p-2.5 rounded-lg" placeholder="Full Name" required
              value={authForm.full_name} onChange={(e) => setAuthForm({ ...authForm, full_name: e.target.value })} />
          )}
          <input className="w-full border p-2.5 rounded-lg" type="email" placeholder="Email" required
            value={authForm.email} onChange={(e) => setAuthForm({ ...authForm, email: e.target.value })} />
          <input className="w-full border p-2.5 rounded-lg" type="password" placeholder="Password" required
            value={authForm.password} onChange={(e) => setAuthForm({ ...authForm, password: e.target.value })} />
          <button className="w-full bg-emerald-600 hover:bg-emerald-700 text-white py-2.5 rounded-lg font-semibold">
            {authMode === "login" ? "Sign In" : "Create Account"}
          </button>
          <button type="button" onClick={() => setAuthMode(authMode === "login" ? "register" : "login")}
            className="w-full text-sm text-emerald-700 underline">
            {authMode === "login" ? "New farmer? Register here" : "Already registered? Sign in"}
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="bg-emerald-700 text-white px-6 py-4 flex justify-between items-center shadow">
        <div className="flex items-center gap-2 font-bold text-xl"><Sprout /> Annadata Pro</div>
        <button onClick={() => { localStorage.removeItem("token"); setToken(null); }}
          className="flex items-center gap-1 text-sm bg-emerald-800 px-3 py-1.5 rounded-lg">
          <LogOut size={16} /> Logout
        </button>
      </header>

      <main className="max-w-6xl mx-auto p-6 space-y-6">
        {error && <div className="p-3 bg-red-100 text-red-800 rounded-lg text-sm">{error}</div>}

        <section className="bg-white p-5 rounded-xl shadow-sm grid md:grid-cols-2 gap-6">
          <div>
            <h2 className="font-semibold text-lg mb-2">1. Select Farm</h2>
            <select className="w-full border p-2.5 rounded-lg" value={selectedFarmId ?? ""}
              onChange={(e) => setSelectedFarmId(Number(e.target.value))}>
              {farms.map((f) => (
                <option key={f.id} value={f.id}>{f.name} ({f.district}, {f.state} • {f.acreage} ac)</option>
              ))}
            </select>
          </div>
          <form onSubmit={handleCreateFarm} className="space-y-2">
            <h2 className="font-semibold text-lg flex items-center gap-1"><PlusCircle size={18} /> Add Farm</h2>
            <div className="grid grid-cols-2 gap-2">
              <input className="border p-2 rounded" placeholder="Farm Name" required value={newFarm.name}
                onChange={(e) => setNewFarm({ ...newFarm, name: e.target.value })} />
              <input className="border p-2 rounded" placeholder="State" value={newFarm.state}
                onChange={(e) => setNewFarm({ ...newFarm, state: e.target.value })} />
              <select className="border p-2 rounded" value={newFarm.soil_type}
                onChange={(e) => setNewFarm({ ...newFarm, soil_type: e.target.value })}>
                {["Alluvial", "Black", "Red", "Loamy", "Sandy"].map((s) => <option key={s}>{s}</option>)}
              </select>
              <select className="border p-2 rounded" value={newFarm.irrigation_type}
                onChange={(e) => setNewFarm({ ...newFarm, irrigation_type: e.target.value })}>
                {["Rainfed", "Canal", "Borewell", "Drip"].map((i) => <option key={i}>{i}</option>)}
              </select>
            </div>
            <button className="bg-emerald-600 text-white px-4 py-2 rounded-lg text-sm font-medium">Save Farm</button>
          </form>
        </section>

        <section className="bg-white p-5 rounded-xl shadow-sm space-y-4">
          <div className="flex flex-wrap justify-between items-center gap-3">
            <h2 className="font-semibold text-lg">2. Soil Report & AI Crop Recommendation</h2>
            <label className="cursor-pointer flex items-center gap-2 bg-slate-100 hover:bg-slate-200 px-3 py-2 rounded-lg text-sm font-medium">
              <Upload size={16} /> Upload Soil PDF/Image (OCR)
              <input type="file" accept=".pdf,image/*" className="hidden" onChange={handleOcrUpload} />
            </label>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-7 gap-3">
            {(["nitrogen", "phosphorus", "potassium", "ph", "ec", "organic_carbon"] as const).map((k) => (
              <div key={k}>
                <label className="text-xs text-slate-500 uppercase">{k.replace("_", " ")}</label>
                <input type="number" step="0.1" className="w-full border p-2 rounded"
                  value={soil[k]} onChange={(e) => setSoil({ ...soil, [k]: Number(e.target.value) })} />
              </div>
            ))}
            <div>
              <label className="text-xs text-slate-500 uppercase">Season</label>
              <select className="w-full border p-2 rounded" value={season} onChange={(e) => setSeason(e.target.value)}>
                {["Kharif", "Rabi", "Zaid", "Annual"].map((s) => <option key={s}>{s}</option>)}
              </select>
            </div>
          </div>
          <button disabled={busy || !selectedFarmId} onClick={handleSaveSoilAndRecommend}
            className="bg-emerald-600 hover:bg-emerald-700 text-white px-5 py-2.5 rounded-lg font-semibold disabled:opacity-50">
            {busy ? "Analyzing with Deep Neural Net..." : "Run Deep Neural Net Recommendation"}
          </button>

          {recResult && (
            <div className="grid md:grid-cols-4 gap-4 pt-2">
              <div className="bg-sky-50 p-4 rounded-xl border border-sky-100">
                <div className="flex items-center gap-1 font-semibold text-sky-800"><CloudSun size={18} /> 7-Day Weather</div>
                <p className="text-sm mt-2">Temp: <b>{recResult.weather.temperature}°C</b></p>
                <p className="text-sm">Humidity: <b>{recResult.weather.humidity}%</b></p>
                <p className="text-sm">Rain (7d): <b>{recResult.weather.rainfall_7d} mm</b></p>
                <p className="text-xs mt-2 font-medium text-sky-700">{recResult.weather.risk_flag}</p>
              </div>
              {recResult.recommendations.map((r: any, idx: number) => (
                <div key={r.crop} className="bg-emerald-50 p-4 rounded-xl border border-emerald-200">
                  <div className="text-xs font-bold text-emerald-700">RANK #{idx + 1}</div>
                  <div className="text-xl font-bold capitalize mt-1">{r.crop}</div>
                  <div className="text-sm text-emerald-800 font-semibold">{r.suitability_score}% DNN Match</div>
                  <div className="text-xs text-slate-600 mt-2">{r.water_note}</div>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="bg-white p-5 rounded-xl shadow-sm grid md:grid-cols-2 gap-6">
          <div>
            <h2 className="font-semibold text-lg flex items-center gap-1 mb-3"><IndianRupee size={18} /> Expenses & Profit</h2>
            <form onSubmit={handleAddExpense} className="grid grid-cols-2 gap-2 mb-4">
              <select className="border p-2 rounded" value={expenseForm.category}
                onChange={(e) => setExpenseForm({ ...expenseForm, category: e.target.value })}>
                {["Seeds", "Fertilizer", "Labor", "Irrigation", "Harvest"].map((c) => <option key={c}>{c}</option>)}
              </select>
              <input type="number" className="border p-2 rounded" placeholder="Cost (INR)"
                value={expenseForm.amount_inr} onChange={(e) => setExpenseForm({ ...expenseForm, amount_inr: Number(e.target.value) })} />
              <input type="number" className="border p-2 rounded" placeholder="Revenue (INR)"
                value={expenseForm.revenue_inr} onChange={(e) => setExpenseForm({ ...expenseForm, revenue_inr: Number(e.target.value) })} />
              <button className="bg-slate-800 text-white rounded font-medium">Add Entry</button>
            </form>
            {finance && (
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="bg-rose-50 p-3 rounded"><div className="text-xs">Expense</div><b>₹{finance.summary.total_expense}</b></div>
                <div className="bg-emerald-50 p-3 rounded"><div className="text-xs">Revenue</div><b>₹{finance.summary.total_revenue}</b></div>
                <div className="bg-indigo-50 p-3 rounded"><div className="text-xs">Net Profit</div><b>₹{finance.summary.net_profit}</b></div>
              </div>
            )}
          </div>
          <div className="h-56">
            {finance?.expenses?.length > 0 && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={finance.expenses.slice(0, 6)}>
                  <XAxis dataKey="category" /><YAxis /><Tooltip />
                  <Bar dataKey="amount_inr" fill="#e11d48" name="Cost ₹" />
                  <Bar dataKey="revenue_inr" fill="#059669" name="Revenue ₹" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
