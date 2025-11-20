

import React, { useState, useEffect, useRef } from 'react';
import { 
  LayoutDashboard, Settings, Database, BrainCircuit, FileText, LogOut, Upload,
  Table as TableIcon, List as ListIcon, Cpu, Activity, Download, Server, ChevronRight,
  PlayCircle, FileSpreadsheet, KeyRound, Network, TrendingUp, History, Plus, ArrowLeft,
  Pencil, Info, SlidersHorizontal, Eye, X, CheckCircle2, AlertTriangle, RefreshCw, Target,
  BarChart2, MessageSquare, Calculator, Dices, Lightbulb, CreditCard, Users, Megaphone,
  Sigma, GitGraph, PieChart as PieChartIcon, Ban, PlugZap, Clock
} from 'lucide-react';
import { 
    BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, LineChart, Line, 
    PieChart, Pie, Cell, Legend 
} from 'recharts';

// Components
import { Tooltip } from './components/Tooltip';

// Services & Types
import { analyzeDatasetStats } from './services/simulationService';
import { PythonMLEngine } from './services/pythonMLService';
import { Dataset, DataRow, ModelInfo, AnalysisReport, UserSettings, ViewMode, AnalysisType, ColumnStats, PredictionResult } from './types';

// --- CONSTANTS ---
const AVAILABLE_ML_MODELS: ModelInfo[] = [
  {
    id: 'logistic-regression',
    name: 'Logistic Regression',
    type: 'ML_Classification',
    description: 'Bağımlı değişkenin kategorik olduğu durumlarda (0/1, Evet/Hayır) olasılık hesaplar.',
    example: 'Bir müşterinin kredi başvurusunun onaylanıp onaylanmayacağı (Onay/Red).'
  },
  {
    id: 'random-forest',
    name: 'Random Forest',
    type: 'ML_Regression_Classification', 
    description: 'Çok sayıda karar ağacını (Decision Tree) birleştirerek daha kararlı ve doğru tahminler yapar.',
    example: 'Bir evin özelliklerine bakarak piyasa değerini tahmin etmek.'
  },
  {
    id: 'xgboost',
    name: 'XGBoost',
    type: 'ML_Regression_Classification',
    description: 'Gradient Boosting tabanlı, yüksek performanslı ve hızlı bir algoritmadır. Yarışmalarda sıkça kullanılır.',
    example: 'Müşteri terk (churn) analizi ve tahmini.'
  },
  {
    id: 'svm',
    name: 'Support Vector Machine',
    type: 'ML_Classification',
    description: 'Verileri en iyi ayıran hiper düzlemi bularak sınıflandırma yapar.',
    example: 'Spam e-postaların tespiti veya görüntü sınıflandırma.'
  },
  {
    id: 'k-means',
    name: 'K-Means Clustering',
    type: 'ML_Clustering',
    description: 'Etiketlenmemiş verileri benzerliklerine göre gruplara (kümelere) ayırır.',
    example: 'Müşterileri harcama alışkanlıklarına göre segmentlere ayırmak.'
  },
  {
    id: 'isolation-forest',
    name: 'Isolation Forest',
    type: 'ML_Anomaly',
    description: 'Veri setindeki anormallikleri (outlier) tespit etmek için kullanılır.',
    example: 'Kredi kartı dolandırıcılık tespiti veya sistem arıza öngörüsü.'
  },
  {
    id: 'arima',
    name: 'ARIMA',
    type: 'ML_Forecasting',
    description: 'Zaman serisi verilerindeki trendi ve otokorelasyonu modelleyerek geleceği tahmin eder.',
    example: 'Gelecek ayki satış rakamlarını tahmin etmek.'
  },
  {
    id: 'prophet',
    name: 'Prophet',
    type: 'ML_Forecasting',
    description: 'Facebook tarafından geliştirilmiş, mevsimsellik ve tatil etkilerini iyi modelleyen bir zaman serisi modelidir.',
    example: 'Bir sonraki tatil dönemindeki web sitesi trafiğini tahmin etmek.'
  },
  {
    id: 'lstm',
    name: 'LSTM',
    type: 'ML_Forecasting',
    description: 'Derin öğrenme tabanlı, karmaşık ve uzun vadeli zaman serisi desenlerini öğrenebilen bir sinir ağı modelidir.',
    example: 'Hisse senedi fiyatlarının gelecekteki hareketlerini tahmin etmek.'
  }
];


const MOCK_SERVERS = ["PROD-DB-01", "TEST-DB-02", "DATA-LAKE-MAIN"];
const MOCK_TABLES = ["musteriler_tbl", "satislar_2024", "log_kayitlari", "finans_ozet"];

// --- APP COMPONENT ---

export default function App() {
  // -- STATE --
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [activePage, setActivePage] = useState<'dashboard' | 'settings' | 'reports'>('dashboard');
  
  const [settings, setSettings] = useState<UserSettings>({
    ldapServer: '',
    ldapPort: ''
  });
  
  // Data Source State
  const [dataSourceType, setDataSourceType] = useState<'UPLOAD' | 'SERVER'>('UPLOAD');
  const [selectedServer, setSelectedServer] = useState('');
  const [selectedTable, setSelectedTable] = useState('');
  
  // Data States
  const [uploadedData, setUploadedData] = useState<Dataset | null>(null);
  const [syntheticData, setSyntheticData] = useState<Dataset | null>(null);
  const [reports, setReports] = useState<AnalysisReport[]>([]);
  
  // Stats State
  const [datasetStats, setDatasetStats] = useState<ColumnStats[]>([]);
  const [syntheticStats, setSyntheticStats] = useState<ColumnStats[]>([]);
  const [showStatsModal, setShowStatsModal] = useState(false);
  
  // Config States
  const [varianceLevel, setVarianceLevel] = useState<number>(10); 
  const [targetAccuracy, setTargetAccuracy] = useState<number>(90); 

  // Process States
  const [viewMode, setViewMode] = useState<ViewMode>(ViewMode.GRID);
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationLogs, setGenerationLogs] = useState<string[]>([]);
  const [generationMetrics, setGenerationMetrics] = useState<{ksScore: number, status: 'SUCCESS' | 'FAIL'} | null>(null);
  
  const [isTraining, setIsTraining] = useState(false);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [showCreateForm, setShowCreateForm] = useState(false);
  
  // Analysis Config
  const [targetColumn, setTargetColumn] = useState<string>('');
  
  // REPORT & SIMULATION MODAL STATE
  const [showReportModal, setShowReportModal] = useState<AnalysisReport | null>(null);
  const [reportTab, setReportTab] = useState<'summary' | 'simulator'>('summary');
  const [simulatorQuestion, setSimulatorQuestion] = useState('');
  const [simulatorInputs, setSimulatorInputs] = useState<{[key:string]: any}>({});
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);
  
  // SYSTEM STATE
  const [serverStatus, setServerStatus] = useState<'checking' | 'online' | 'offline'>('checking');


  // Login Form State
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');

  const logsEndRef = useRef<HTMLDivElement>(null);

  // Check server health on startup
  useEffect(() => {
    const checkServer = async () => {
      const isOnline = await PythonMLEngine.checkHealth();
      setServerStatus(isOnline ? 'online' : 'offline');
    };
    if(isAuthenticated){
       checkServer();
       const interval = setInterval(checkServer, 10000); // Check every 10 seconds
       return () => clearInterval(interval);
    }
  }, [isAuthenticated]);


  // Scroll to bottom of logs
  useEffect(() => {
    if (logsEndRef.current) {
      logsEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [generationLogs]);

  // -- HANDLERS --

  const handleLogin = (e: React.FormEvent) => {
    e.preventDefault();
    if (username && password) {
      setIsAuthenticated(true);
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (evt) => {
      const text = evt.target?.result as string;
      const lines = text.split('\n').filter(l => l.trim() !== '');
      const headers = lines[0].split(',').map(h => h.trim());
      const rows = lines.slice(1).map(line => {
        const values = line.split(',');
        const row: DataRow = {};
        headers.forEach((header, i) => {
          const val = values[i]?.trim();
          row[header] = isNaN(Number(val)) || val === '' ? val : Number(val);
        });
        return row;
      });

      setUploadedData({
        name: file.name,
        columns: headers,
        data: rows,
        sourceType: 'UPLOAD'
      });
      
      setDatasetStats(analyzeDatasetStats(rows));
      // Reset steps
      setSyntheticData(null);
      setSyntheticStats([]);
      setGenerationMetrics(null);
      setGenerationLogs([]);
    };
    reader.readAsText(file);
  };

  const handleServerDataLoad = () => {
    if(!selectedServer || !selectedTable) return;
    
    const mockData: DataRow[] = Array.from({length: 50}).map((_, i) => ({
      id: i + 1,
      kategori: ['Elektronik', 'Giyim', 'Ev', 'Kozmetik'][Math.floor(Math.random() * 4)],
      fiyat: Math.floor(Math.random() * 2000) + 100,
      musteri_yas: Math.floor(Math.random() * 50) + 18,
      satin_alma_skoru: parseFloat(Math.random().toFixed(2)),
      islem_durumu: Math.random() > 0.1 ? 'Basarili' : 'Iade'
    }));

    setUploadedData({
      name: `${selectedServer}/${selectedTable}`,
      columns: Object.keys(mockData[0]),
      data: mockData,
      sourceType: 'SERVER'
    });

    setDatasetStats(analyzeDatasetStats(mockData));
    setSyntheticData(null);
    setSyntheticStats([]);
    setGenerationMetrics(null);
    setGenerationLogs([]);
  };

  const handleGenerateSyntheticSDV = async () => {
    if (!uploadedData || serverStatus !== 'online') return;
    setIsGenerating(true);
    setGenerationLogs(["Python Backend'e bağlanılıyor...", "SDV (Gerçek Üretken Model) başlatılıyor..."]);
    setGenerationMetrics(null);
    setSyntheticData(null);
    setSyntheticStats([]);

    try {
      const addLog = (msg: string) => setGenerationLogs(prev => [...prev, msg]);

      const result = await PythonMLEngine.generateSyntheticData(
        uploadedData.data
      );
      
      addLog("✅ Sentetik veri başarıyla oluşturuldu.");
      setSyntheticData({
          name: `SDV_${uploadedData.name}`,
          columns: uploadedData.columns,
          data: result.data
      });
      setSyntheticStats(analyzeDatasetStats(result.data));
      // Since real SDV doesn't produce a simple KS score, we just show success.
      setGenerationMetrics({ ksScore: 99, status: 'SUCCESS' });

    } catch (error) {
       const errorMessage = `HATA: ${error instanceof Error ? error.message : String(error)}`;
       setGenerationLogs(prev => [...prev, errorMessage]);
       setGenerationMetrics({ ksScore: 0, status: 'FAIL' });
       alert(`Sentetik veri oluşturma hatası: ${errorMessage}`);
    } finally {
      setIsGenerating(false);
    }
  };

  const handleTrainAndAnalyze = async () => {
    if (!syntheticData || !targetColumn || !selectedModel || !uploadedData || serverStatus !== 'online') return;
    setIsTraining(true);
    try {
      const modelInfo = AVAILABLE_ML_MODELS.find(m => m.id === selectedModel);
      if (!modelInfo) return;

      const result = await PythonMLEngine.train(
        syntheticData.data,
        targetColumn,
        selectedModel
      );

      const newReport: AnalysisReport = {
        id: Date.now().toString(),
        date: new Date().toLocaleString('tr-TR'),
        datasetName: syntheticData.name,
        targetColumn,
        analysisType: modelInfo.type,
        modelUsed: modelInfo.name,
        accuracy: result.accuracy,
        insights: result.insights,
        chartData: result.featureImportance,
        featureColumns: syntheticData.columns.filter(c => c !== targetColumn),
        sourceDataSnapshot: uploadedData,
        syntheticDataSnapshot: syntheticData,
        configVariance: varianceLevel,
        configAccuracy: targetAccuracy
      };

      setReports(prev => [newReport, ...prev]);
      setShowReportModal(newReport);
      setReportTab('summary');
      setShowCreateForm(false);
      
      setSyntheticData(null);
      setSyntheticStats([]);
      setUploadedData(null);
      setSelectedModel('');
      setTargetColumn('');
      setGenerationMetrics(null);
      setGenerationLogs([]);

    } catch (error) {
      console.error(error);
      alert(`Analiz hatası: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      setIsTraining(false);
    }
  };

  const handleEditReport = (report: AnalysisReport) => {
    if (report.sourceDataSnapshot) {
      setUploadedData(report.sourceDataSnapshot);
      setDatasetStats(analyzeDatasetStats(report.sourceDataSnapshot.data));
    }
    if (report.syntheticDataSnapshot) {
      setSyntheticData(report.syntheticDataSnapshot);
      setSyntheticStats(analyzeDatasetStats(report.syntheticDataSnapshot.data));
      setGenerationMetrics({ ksScore: 92, status: 'SUCCESS' }); 
      setGenerationLogs(['Önceki analiz verileri yüklendi.']);
    }
    if (report.configVariance) setVarianceLevel(report.configVariance);
    if (report.configAccuracy) setTargetAccuracy(report.configAccuracy);

    const foundModel = AVAILABLE_ML_MODELS.find(m => m.name === report.modelUsed);
    if(foundModel) setSelectedModel(foundModel.id);
    
    setTargetColumn(report.targetColumn);
    setShowCreateForm(true);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleRunPrediction = async () => {
      if(!showReportModal || !showReportModal.syntheticDataSnapshot) return;
      setIsPredicting(true);
      
      try {
          const result = await PythonMLEngine.predict(
            showReportModal.modelUsed, // Use the name from the report
            simulatorInputs,
            showReportModal.targetColumn
          );
          
          setPredictionResult(result);
      } catch(e) {
          console.error(e);
          alert(`Tahmin hatası: ${e instanceof Error ? e.message : String(e)}`);
      } finally {
          setIsPredicting(false);
      }
  };

  const fillSimulatorWithRandomData = () => {
    if (showReportModal && showReportModal.syntheticDataSnapshot && showReportModal.featureColumns) {
       const randomRow = showReportModal.syntheticDataSnapshot.data[
          Math.floor(Math.random() * showReportModal.syntheticDataSnapshot.data.length)
       ];
       
       const newInputs: any = {};
       showReportModal.featureColumns.forEach(col => {
           newInputs[col] = randomRow[col] !== undefined ? randomRow[col] : '';
       });
       
       setSimulatorInputs(newInputs);
       setPredictionResult(null); 
    }
  };

  useEffect(() => {
      if(showReportModal && reportTab === 'simulator' && showReportModal.featureColumns) {
         fillSimulatorWithRandomData();
         setSimulatorQuestion('');
      }
  }, [reportTab, showReportModal]);

  const renderSimulatorField = (col: string) => {
     let uniqueValues: string[] = [];
     if (showReportModal?.syntheticDataSnapshot) {
         const values = showReportModal.syntheticDataSnapshot.data.map(r => String(r[col]));
         const set = new Set(values);
         if (set.size < 15) {
             uniqueValues = Array.from(set);
         }
     }

     return (
        <div key={col} className="grid grid-cols-3 gap-2 items-center hover:bg-gray-50 p-1 rounded">
            <label className="text-xs font-semibold text-gray-600 truncate" title={col}>{col}</label>
            <div className="col-span-2">
                {uniqueValues.length > 0 ? (
                    <select
                        className="w-full p-2 bg-white border border-gray-300 rounded text-sm focus:border-teal-500 focus:ring-1 focus:ring-teal-500 outline-none transition shadow-sm"
                        value={simulatorInputs[col] || ''}
                        onChange={(e) => setSimulatorInputs({...simulatorInputs, [col]: e.target.value})}
                    >
                        <option value="">Seçiniz...</option>
                        {uniqueValues.map(v => <option key={v} value={v}>{v}</option>)}
                    </select>
                ) : (
                    <input 
                        type="text" 
                        className="w-full p-2 bg-white border border-gray-300 rounded text-sm focus:border-teal-500 focus:ring-1 focus:ring-teal-500 outline-none transition shadow-sm placeholder-gray-400"
                        placeholder={`Değer girin...`}
                        value={simulatorInputs[col] || ''}
                        onChange={(e) => setSimulatorInputs({...simulatorInputs, [col]: e.target.value})}
                    />
                )}
            </div>
        </div>
     );
  };

  const checkModelCompatibility = (model: ModelInfo, targetCol: string): { compatible: boolean, reason?: string } => {
     if (!uploadedData || !targetCol) return { compatible: true };
     
     const sampleVal = uploadedData.data[0][targetCol];
     const isNumeric = typeof sampleVal === 'number';
     
     if(model.type.includes('Forecasting') && !isNumeric){
        return { compatible: false, reason: "Zaman serisi modelleri sayısal hedef gerektirir." };
     }

     if(!model.type.includes('Forecasting') && isNumeric){
         const uniqueCount = new Set(uploadedData.data.map(r => r[targetCol])).size;
         if(uniqueCount < 10 && !model.type.includes('Regression')){
            // It's a numeric classifier
         } else if (uniqueCount >= 10 && !model.type.includes('Regression')){
            // It's a regression problem
            if(model.type.includes('Classification')){
                 return { compatible: false, reason: "Bu model kategorik hedef gerektirir." };
            }
         }
     }
     
     return { compatible: true };
  };

  if (!isAuthenticated) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50 relative overflow-y-auto">
         <div className="bg-white p-8 rounded-2xl shadow-xl w-full max-w-md border border-gray-200 z-10">
          <div className="flex justify-center mb-6">
            <div className="p-4 bg-teal-50 rounded-full shadow-sm border border-teal-100">
              <Activity size={48} className="text-teal-600" />
            </div>
          </div>
          <h2 className="text-3xl font-bold text-center mb-2 text-gray-800 tracking-tight">SynthoMind</h2>
          <p className="text-center text-gray-500 mb-8">Sentetik Veri & ML Platformu</p>
          <form onSubmit={handleLogin} className="space-y-5">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">LDAP Kullanıcı Adı</label>
              <input type="text" required value={username} onChange={(e) => setUsername(e.target.value)} className="w-full p-3 bg-white border border-gray-300 text-gray-900 rounded-xl focus:ring-2 focus:ring-teal-500 outline-none placeholder-gray-400" placeholder="kullanici.adi" />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Parola</label>
              <input type="password" required value={password} onChange={(e) => setPassword(e.target.value)} className="w-full p-3 bg-white border border-gray-300 text-gray-900 rounded-xl focus:ring-2 focus:ring-teal-500 outline-none placeholder-gray-400" placeholder="••••••••" />
            </div>
            <button type="submit" className="w-full py-3.5 px-4 bg-gradient-to-r from-teal-600 to-blue-600 hover:from-teal-500 hover:to-blue-500 text-white font-bold rounded-xl shadow-lg">Oturum Aç</button>
          </form>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-gray-50">
      <header className="bg-white border-b border-gray-200 px-6 py-3 sticky top-0 z-30 shadow-sm flex justify-between items-center">
        <div className="flex items-center gap-3">
          <div className="bg-teal-600 p-2 rounded-lg shadow-lg shadow-teal-200"><Activity className="text-white" size={22} /></div>
          <span className="font-bold text-xl tracking-tight text-gray-800">SynthoMind</span>
        </div>
        <nav className="flex items-center gap-2">
           <div className="flex items-center gap-2 mr-4">
              {serverStatus === 'online' && <div className="flex items-center gap-1.5 text-xs text-green-600 bg-green-50 px-2 py-1 rounded-full"><PlugZap size={14} /> <span className="font-medium">Python Engine Online</span></div>}
              {serverStatus === 'offline' && <div className="flex items-center gap-1.5 text-xs text-red-600 bg-red-50 px-2 py-1 rounded-full"><Ban size={14} /> <span className="font-medium">Python Engine Offline</span></div>}
              {serverStatus === 'checking' && <div className="flex items-center gap-1.5 text-xs text-gray-500 animate-pulse"><Clock size={14} /> <span>Checking...</span></div>}
           </div>
           <div className="h-8 w-px bg-gray-200 mx-2"></div>
           <button onClick={() => { setActivePage('dashboard'); setShowCreateForm(false); }} className={`flex flex-col items-center justify-center px-4 py-2 rounded-lg transition text-xs font-medium gap-1 ${activePage === 'dashboard' ? 'text-teal-600 bg-teal-50' : 'text-gray-500 hover:bg-gray-100'}`}><LayoutDashboard size={20} /> <span>Panel</span></button>
           <button onClick={() => setActivePage('reports')} className={`flex flex-col items-center justify-center px-4 py-2 rounded-lg transition text-xs font-medium gap-1 ${activePage === 'reports' ? 'text-teal-600 bg-teal-50' : 'text-gray-500 hover:bg-gray-100'}`}><FileText size={20} /> <span>Arşiv</span></button>
           <button onClick={() => setActivePage('settings')} className={`flex flex-col items-center justify-center px-4 py-2 rounded-lg transition text-xs font-medium gap-1 ${activePage === 'settings' ? 'text-teal-600 bg-teal-50' : 'text-gray-500 hover:bg-gray-100'}`}><Settings size={20} /> <span>Ayarlar</span></button>
           <div className="h-8 w-px bg-gray-200 mx-2"></div>
           <button onClick={() => setIsAuthenticated(false)} className="p-2 text-gray-400 hover:text-red-500 rounded-full transition"><LogOut size={18} /></button>
        </nav>
      </header>

      <main className="flex-1 max-w-7xl mx-auto w-full p-6">
        {activePage === 'settings' && (
           <div className="bg-white p-10 rounded-2xl shadow border border-gray-200 text-center">
              <h2 className="text-xl font-bold text-gray-800 mb-4">Ayarlar</h2>
              <p className="text-gray-500">LDAP Ayarları ve Sistem Konfigürasyonu</p>
              <div className="max-w-md mx-auto mt-6 text-left">
                 <label className="block text-sm font-bold mb-1 text-gray-700">LDAP Sunucu</label>
                 <input type="text" value={settings.ldapServer} onChange={e=>setSettings({...settings, ldapServer: e.target.value})} className="w-full border border-gray-300 p-2 rounded bg-white text-gray-900"/>
              </div>
           </div>
        )}

        {activePage === 'reports' && (
            <div className="bg-white rounded-2xl shadow-sm border border-gray-200 overflow-hidden">
                <div className="p-6 border-b"><h2 className="text-lg font-bold">Analiz Arşivi</h2></div>
                <table className="w-full text-sm text-left text-gray-500">
                    <thead className="text-xs text-gray-700 uppercase bg-gray-50"><tr><th className="px-6 py-3">Tarih</th><th className="px-6 py-3">Veri Seti</th><th className="px-6 py-3">Model</th><th className="px-6 py-3">Doğruluk</th><th className="px-6 py-3 text-right">İşlem</th></tr></thead>
                    <tbody>{reports.map(r => (<tr key={r.id} className="bg-white border-b hover:bg-gray-50"><td className="px-6 py-4">{r.date}</td><td className="px-6 py-4 font-bold text-gray-900">{r.datasetName}</td><td className="px-6 py-4">{r.modelUsed}</td><td className="px-6 py-4 text-green-600 font-bold">% {r.accuracy}</td><td className="px-6 py-4 text-right"><button onClick={()=>setShowReportModal(r)} className="text-teal-600 hover:underline">Görüntüle</button></td></tr>))}</tbody>
                </table>
            </div>
        )}

        {activePage === 'dashboard' && (
          <div className="space-y-8">
            <div className="flex justify-between items-end">
               <div><h1 className="text-2xl font-bold text-gray-800">Kontrol Paneli</h1><p className="text-sm text-gray-500">{showCreateForm ? 'Sentetik Veri & ML İşlem Sihirbazı' : 'Analizlere genel bakış.'}</p></div>
               <div className="flex items-center gap-3">
                 {!showCreateForm && (<button onClick={() => { setUploadedData(null); setSyntheticData(null); setDatasetStats([]); setSyntheticStats([]); setSelectedModel(''); setTargetColumn(''); setGenerationLogs([]); setGenerationMetrics(null); setShowCreateForm(true); }} className="flex items-center gap-2 px-4 py-2 bg-teal-600 text-white rounded-lg font-bold hover:bg-teal-700 transition shadow"><Plus size={18} /> Yeni Analiz</button>)}
                 {showCreateForm && (<button onClick={() => setShowCreateForm(false)} className="flex items-center gap-2 px-4 py-2 bg-gray-200 text-gray-700 rounded-lg font-bold hover:bg-gray-300 transition"><ArrowLeft size={18} /> İptal</button>)}
               </div>
            </div>
            
            {showCreateForm && (
            <section className="animate-in fade-in slide-in-from-bottom-4 duration-300 space-y-6">
              <div className="bg-white p-6 rounded-2xl shadow-sm border border-gray-200">
                  <h3 className="font-bold text-gray-800 mb-4 flex items-center gap-2 text-lg"><div className="w-8 h-8 rounded-full bg-teal-100 text-teal-600 flex items-center justify-center text-sm border border-teal-200">1</div>Veri Kaynağı</h3>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      <div>
                        <div className="flex bg-gray-100 p-1 rounded-lg mb-4">
                            <button onClick={() => setDataSourceType('UPLOAD')} className={`flex-1 py-2 text-sm font-medium rounded-md transition ${dataSourceType === 'UPLOAD' ? 'bg-white shadow text-teal-600' : 'text-gray-500'}`}>Dosya Yükle</button>
                            <button onClick={() => setDataSourceType('SERVER')} className={`flex-1 py-2 text-sm font-medium rounded-md transition ${dataSourceType === 'SERVER' ? 'bg-white shadow text-teal-600' : 'text-gray-500'}`}>Sunucudan Çek</button>
                        </div>
                        {dataSourceType === 'UPLOAD' ? (
                            <div className="border-2 border-dashed border-gray-300 rounded-xl p-6 text-center hover:bg-teal-50/30 transition cursor-pointer relative bg-white">
                                <input type="file" accept=".csv,.xlsx" onChange={handleFileUpload} className="absolute inset-0 opacity-0 cursor-pointer" />
                                <Upload className="h-8 w-8 text-teal-400 mx-auto mb-2" /><p className="text-sm text-gray-600">Excel veya CSV sürükleyin</p>
                            </div>
                        ) : (
                            <div className="space-y-3">
                                <select value={selectedServer} onChange={(e)=>setSelectedServer(e.target.value)} className="w-full p-2 border border-gray-300 rounded text-sm bg-white text-gray-900 focus:ring-2 focus:ring-teal-500 outline-none"><option value="">Sunucu Seç...</option>{MOCK_SERVERS.map(s=><option key={s} value={s}>{s}</option>)}</select>
                                <select value={selectedTable} onChange={(e)=>setSelectedTable(e.target.value)} className="w-full p-2 border border-gray-300 rounded text-sm bg-white text-gray-900 focus:ring-2 focus:ring-teal-500 outline-none" disabled={!selectedServer}><option value="">Tablo Seç...</option>{MOCK_TABLES.map(t=><option key={t} value={t}>{t}</option>)}</select>
                                <button onClick={handleServerDataLoad} disabled={!selectedTable} className="w-full py-2 bg-teal-600 text-white rounded hover:bg-teal-700 disabled:bg-gray-300 text-sm">Bağlan</button>
                            </div>
                        )}
                      </div>
                      <div className="bg-gray-50 rounded-xl p-4 border border-gray-200 flex flex-col justify-center">
                          {uploadedData ? (
                              <div className="text-center"><CheckCircle2 className="mx-auto text-green-500 mb-2" size={32} /><p className="font-bold text-gray-800">{uploadedData.name}</p><p className="text-sm text-gray-500">{uploadedData.data.length} Satır | {uploadedData.columns.length} Kolon</p><button onClick={() => setShowStatsModal(true)} className="mt-4 text-xs bg-white border border-gray-300 px-3 py-1.5 rounded hover:bg-gray-100 flex items-center gap-1 mx-auto text-gray-700"><Eye size={12}/> İstatistikleri İncele</button></div>
                          ) : (
                              <div className="text-center text-gray-400"><Database className="mx-auto mb-2 opacity-50" size={32} /><p className="text-sm">Veri yüklenmedi</p></div>
                          )}
                      </div>
                  </div>
              </div>

              <div className={`bg-white p-6 rounded-2xl shadow-sm border border-gray-200 transition-opacity duration-500 ${uploadedData ? 'opacity-100' : 'opacity-50 pointer-events-none grayscale'}`}>
                 <h3 className="font-bold text-gray-800 mb-4 flex items-center gap-2 text-lg"><div className="w-8 h-8 rounded-full bg-teal-100 text-teal-600 flex items-center justify-center text-sm border border-teal-200">2</div>Sentetik Veri Oluşturma</h3>
                 <div className="grid md:grid-cols-2 gap-6">
                   <div className="space-y-4">
                      <div className="p-3 bg-sky-50 border border-sky-200 rounded-lg text-xs text-sky-800">
                        Bu işlem, verinizin yapısını öğrenen ve istatistiksel olarak benzer yeni veriler üreten **Gerçek bir Üretken AI (Generative AI)** modelini Python sunucunuzda çalıştırır.
                      </div>
                      <Tooltip content="Bu özellik, arka planda çalışan Python sunucusuna (Gerçek ML Motoru) ihtiyaç duyar.">
                        <button 
                          onClick={handleGenerateSyntheticSDV} 
                          disabled={isGenerating || serverStatus !== 'online'} 
                          className="w-full py-2.5 bg-gradient-to-r from-sky-500 to-cyan-500 text-white rounded-lg font-bold shadow hover:from-sky-600 disabled:from-gray-300 disabled:to-gray-400 flex items-center justify-center gap-2"
                        >
                          {isGenerating ? <><RefreshCw className="animate-spin" size={16}/> Oluşturuluyor...</> : <><Dices size={16}/> Gerçek SDV ile Veri Üret</>}
                        </button>
                      </Tooltip>
                   </div>
                   <div className="bg-gray-50 rounded-xl p-4 border border-gray-200">
                       {generationLogs.length > 0 ? (
                          <div className="h-40 overflow-y-auto text-xs text-gray-500 space-y-1.5 font-mono pr-2">
                             {generationLogs.map((log,i)=><p key={i} className="flex gap-2 items-start"><ChevronRight size={12} className="mt-0.5 shrink-0"/><span>{log}</span></p>)}
                             <div ref={logsEndRef} />
                          </div>
                       ) : (
                          <div className="flex items-center justify-center h-full text-gray-400"><p>Loglar burada görünecek...</p></div>
                       )}
                   </div>
                 </div>
                 {generationMetrics && (
                     <div className={`mt-4 p-3 rounded-lg flex items-center gap-3 text-sm border ${generationMetrics.status === 'SUCCESS' ? 'bg-green-50 text-green-800 border-green-200' : 'bg-red-50 text-red-800 border-red-200'}`}>
                        {generationMetrics.status === 'SUCCESS' ? <CheckCircle2 size={18}/> : <AlertTriangle size={18}/>}
                        <span>{generationMetrics.status === 'SUCCESS' ? 'Sentetik veri başarıyla oluşturuldu.' : 'Sentetik veri oluşturulamadı.'}</span>
                        <button onClick={() => setShowStatsModal(true)} className="ml-auto text-xs bg-white border border-gray-300 px-3 py-1.5 rounded hover:bg-gray-100 flex items-center gap-1 text-gray-700 shadow-sm"><PieChartIcon size={12}/> Karşılaştır</button>
                     </div>
                 )}
              </div>

              <div className={`bg-white p-6 rounded-2xl shadow-sm border border-gray-200 transition-opacity duration-500 ${syntheticData ? 'opacity-100' : 'opacity-50 pointer-events-none grayscale'}`}>
                 <h3 className="font-bold text-gray-800 mb-4 flex items-center gap-2 text-lg"><div className="w-8 h-8 rounded-full bg-teal-100 text-teal-600 flex items-center justify-center text-sm border border-teal-200">3</div>Model Eğitimi & Analiz</h3>
                 <div className="grid md:grid-cols-2 gap-6 items-start">
                    <div>
                      <label className="text-sm font-medium text-gray-700 mb-1 block">Analiz Hedefi (Tahmin Edilecek Kolon)</label>
                      <div className="flex items-center gap-2 p-2 bg-amber-50 border border-amber-200 rounded-lg mb-4 text-amber-800 text-xs"><Info size={14}/> <p>Modelin neyi tahmin edeceğini seçin. Örneğin "fiyat" (Regresyon) veya "islem_durumu" (Sınıflandırma).</p></div>
                      <select value={targetColumn} onChange={e => setTargetColumn(e.target.value)} className="w-full p-2 border border-gray-300 rounded bg-white text-gray-900 focus:ring-2 focus:ring-teal-500 outline-none">
                         <option value="">Hedef Kolon Seç...</option>
                         {uploadedData?.columns.map(c => <option key={c} value={c}>{c}</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="text-sm font-medium text-gray-700 mb-1 block">Makine Öğrenmesi Modeli</label>
                      <div className="grid grid-cols-2 gap-2 mt-2">
                        {AVAILABLE_ML_MODELS.map(model => {
                           const compatibility = checkModelCompatibility(model, targetColumn);
                           const isDisabled = !targetColumn || !compatibility.compatible;
                           return (
                             <Tooltip key={model.id} content={
                                <div className="text-left">
                                  <p className="font-bold mb-1">{model.name}</p>
                                  <p className="mb-2">{model.description}</p>
                                  <p className="text-gray-400 text-xs border-t border-gray-600 pt-1 mt-1">Örnek: {model.example}</p>
                                  {!compatibility.compatible && <p className="mt-2 text-red-400 font-bold border-t border-red-500 pt-1">{compatibility.reason}</p>}
                                </div>
                             }>
                                <button
                                  onClick={() => !isDisabled && setSelectedModel(model.id)}
                                  disabled={isDisabled}
                                  className={`p-2 border rounded-lg text-xs text-left transition ${selectedModel === model.id ? 'bg-teal-600 text-white border-teal-700 shadow-md' : 'bg-white hover:bg-teal-50/50 hover:border-teal-300'} ${isDisabled ? 'opacity-50 cursor-not-allowed bg-gray-100' : ''}`}
                                >
                                  <div className="flex items-center justify-between">
                                    <span className="font-bold">{model.name}</span>
                                    {!compatibility.compatible && <Ban size={12} className="text-red-500"/>}
                                  </div>
                                </button>
                             </Tooltip>
                           )
                         })}
                      </div>
                    </div>
                 </div>
                 <div className="mt-6 border-t pt-4">
                     <Tooltip content="Bu özellik, arka planda çalışan Python sunucusuna (Gerçek ML Motoru) ihtiyaç duyar.">
                        <button 
                          onClick={handleTrainAndAnalyze} 
                          disabled={!selectedModel || isTraining || serverStatus !== 'online'} 
                          className="w-full py-3 bg-gradient-to-r from-blue-600 to-indigo-600 text-white rounded-lg font-bold shadow hover:from-blue-700 disabled:from-gray-300 disabled:to-gray-400 flex items-center justify-center gap-2"
                        >
                          {isTraining ? <><RefreshCw className="animate-spin" size={18}/> Analiz Ediliyor...</> : <><BrainCircuit size={18}/> Modeli Eğit & Analizi Başlat</>}
                        </button>
                      </Tooltip>
                 </div>
              </div>

            </section>
            )}

            {!showCreateForm && (
              <section>
                 <div className="flex justify-between items-center mb-4">
                     <h2 className="text-lg font-bold text-gray-800">Analiz Raporları</h2>
                     <div className="flex items-center gap-1 p-1 bg-gray-200 rounded-lg">
                        <button onClick={() => setViewMode(ViewMode.GRID)} className={`p-1.5 rounded ${viewMode === ViewMode.GRID ? 'bg-white shadow' : 'text-gray-500'}`}><TableIcon size={18} /></button>
                        <button onClick={() => setViewMode(ViewMode.LIST)} className={`p-1.5 rounded ${viewMode === ViewMode.LIST ? 'bg-white shadow' : 'text-gray-500'}`}><ListIcon size={18} /></button>
                     </div>
                 </div>
                 {reports.length === 0 ? (
                    <div className="text-center py-16 bg-white border border-gray-200 rounded-2xl">
                       <FileText size={48} className="mx-auto text-gray-300 mb-4" />
                       <h3 className="text-lg font-bold text-gray-600">Henüz Analiz Yok</h3>
                       <p className="text-sm text-gray-400">Yeni bir analiz oluşturarak başlayın.</p>
                    </div>
                 ) : (
                    <div className={`grid gap-6 ${viewMode === ViewMode.GRID ? 'grid-cols-1 md:grid-cols-2 lg:grid-cols-3' : 'grid-cols-1'}`}>
                       {reports.map(report => (
                         <div key={report.id} className="bg-white rounded-2xl p-5 border border-gray-200 shadow-sm hover:shadow-lg hover:border-teal-200 transition-all flex flex-col">
                            <div className="flex-1">
                              <p className="text-xs text-gray-400">{report.date}</p>
                              <p className="font-bold text-gray-800 mt-1 truncate">{report.datasetName}</p>
                              <div className="mt-2 text-xs space-y-1.5 text-gray-600">
                                 <p className="flex items-center gap-2"><Target size={12}/> Hedef: <strong>{report.targetColumn}</strong></p>
                                 <p className="flex items-center gap-2"><BrainCircuit size={12}/> Model: <strong>{report.modelUsed}</strong></p>
                              </div>
                            </div>
                            <div className="mt-4 pt-4 border-t border-gray-100 flex items-center justify-between">
                               <div className="text-center">
                                  <p className="text-xs text-gray-500">Doğruluk</p>
                                  <p className="text-xl font-bold text-green-600">%{report.accuracy}</p>
                               </div>
                               <div className="flex items-center gap-2">
                                  <button onClick={() => handleEditReport(report)} className="p-2 text-gray-400 hover:bg-gray-100 rounded-full"><Pencil size={16} /></button>
                                  <button onClick={() => setShowReportModal(report)} className="px-4 py-2 bg-teal-50 text-teal-700 rounded-lg font-bold hover:bg-teal-100 text-sm">Raporu Aç</button>
                               </div>
                            </div>
                         </div>
                       ))}
                    </div>
                 )}
              </section>
            )}
            
          </div>
        )}
      </main>
      
       {showReportModal && (
        <div className="fixed inset-0 bg-black/30 z-40 flex justify-center items-center p-4 animate-in fade-in duration-200">
          <div className="bg-gray-50 rounded-2xl shadow-2xl w-full max-w-6xl h-[95vh] flex flex-col overflow-hidden border border-gray-200">
             <div className="p-4 border-b bg-white flex justify-between items-center shrink-0">
                <div>
                   <h2 className="text-lg font-bold text-gray-800">Analiz Raporu: {showReportModal.datasetName}</h2>
                   <p className="text-xs text-gray-500">{showReportModal.date} | Model: {showReportModal.modelUsed}</p>
                </div>
                <div className="flex items-center gap-2">
                  <div className="flex bg-gray-100 p-1 rounded-lg">
                    <button onClick={() => setReportTab('summary')} className={`px-3 py-1 text-sm font-medium rounded-md transition ${reportTab === 'summary' ? 'bg-white shadow text-teal-600' : 'text-gray-500'}`}>Özet</button>
                    <button onClick={() => setReportTab('simulator')} className={`px-3 py-1 text-sm font-medium rounded-md transition ${reportTab === 'simulator' ? 'bg-white shadow text-teal-600' : 'text-gray-500'}`}>Simülatör</button>
                  </div>
                  <button onClick={() => setShowReportModal(null)} className="p-2 text-gray-400 hover:bg-gray-100 rounded-full"><X size={20}/></button>
                </div>
             </div>
             <div className="flex-1 overflow-y-auto p-6">
                {reportTab === 'summary' ? (
                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                     <div className="lg:col-span-1 space-y-6">
                        <div className="bg-white p-5 rounded-xl border">
                           <h3 className="text-sm font-bold mb-2">Temel Bulgular</h3>
                           <pre className="text-xs text-gray-700 whitespace-pre-wrap font-sans">{showReportModal.insights}</pre>
                        </div>
                        <div className="bg-white p-5 rounded-xl border">
                           <h3 className="text-sm font-bold mb-1">Doğruluk Skoru</h3>
                           <p className="text-4xl font-bold text-green-600">%{showReportModal.accuracy}</p>
                        </div>
                     </div>
                     <div className="lg:col-span-2 bg-white p-5 rounded-xl border">
                        <h3 className="text-sm font-bold mb-4">Özellik Önem Düzeyleri (Feature Importance)</h3>
                        <ResponsiveContainer width="100%" height={400}>
                           <BarChart data={showReportModal.chartData} layout="vertical" margin={{ left: 20 }}>
                              <CartesianGrid strokeDasharray="3 3" />
                              <XAxis type="number" />
                              <YAxis dataKey="name" type="category" width={100} />
                              <RechartsTooltip />
                              <Bar dataKey="value" fill="#4f46e5" />
                           </BarChart>
                        </ResponsiveContainer>
                     </div>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                      {/* SIMULATOR INPUTS */}
                      <div className="bg-white p-6 rounded-xl border">
                         <div className="mb-4 p-4 bg-teal-50/70 border border-teal-200 text-teal-800 rounded-lg text-xs space-y-2">
                           <p className="font-bold flex items-center gap-2"><Lightbulb size={14}/> Senaryo Örnekleri (Bankacılık)</p>
                           <ul className="list-disc list-inside text-teal-700">
                              <li><span className="font-semibold">Kredi Riski:</span> Bir müşterinin gelirini ve yaşını değiştirerek kredi skorunun nasıl etkileneceğini tahmin edin.</li>
                              <li><span className="font-semibold">Müşteri Terki (Churn):</span> Müşterinin son 3 aydaki işlem adedini düşürerek "Terk Eder / Kalır" olasılığını görün.</li>
                              <li><span className="font-semibold">Kampanya Başarısı:</span> Müşteriye sunulan puanı artırarak kampanyaya katılma ihtimalini analiz edin.</li>
                           </ul>
                         </div>
                         <h3 className="font-bold text-gray-800 mb-2">Soru / Senaryo</h3>
                         <textarea value={simulatorQuestion} onChange={e=>setSimulatorQuestion(e.target.value)} rows={2} placeholder="Tahmin etmek istediğiniz senaryoyu yazın (opsiyonel)..." className="w-full p-2 border border-gray-300 rounded text-sm bg-white text-gray-900 mb-4 focus:ring-1 focus:ring-teal-500 outline-none"></textarea>
                         
                         <div className="flex justify-between items-center mb-2">
                           <h3 className="font-bold text-gray-800">Parametreler</h3>
                           <button onClick={fillSimulatorWithRandomData} className="text-xs flex items-center gap-1 text-teal-600 hover:underline"><RefreshCw size={12}/> Rastgele Doldur</button>
                         </div>
                         <div className="space-y-2 max-h-80 overflow-y-auto pr-2">
                            {showReportModal.featureColumns?.map(col => renderSimulatorField(col))}
                         </div>
                         <button onClick={handleRunPrediction} disabled={isPredicting} className="w-full mt-4 py-2 bg-teal-600 text-white font-bold rounded-lg hover:bg-teal-700 disabled:bg-gray-400 flex items-center justify-center gap-2">
                           {isPredicting ? <><RefreshCw className="animate-spin" size={16}/> Hesaplanıyor...</> : <><Calculator size={16}/> Modelden Yanıt İste</>}
                         </button>
                      </div>
                      {/* SIMULATOR OUTPUT */}
                      <div className="bg-white p-6 rounded-xl border flex flex-col">
                         {predictionResult ? (
                            <>
                              <div className="text-center mb-4">
                                <p className="text-sm text-gray-500">Tahmin Sonucu</p>
                                <p className="text-4xl font-bold text-teal-600 my-2">{typeof predictionResult.predictedValue === 'number' ? predictionResult.predictedValue.toFixed(2) : predictionResult.predictedValue}</p>
                                <div className="inline-flex items-center gap-2 bg-gray-100 px-3 py-1 rounded-full text-xs font-medium">
                                  <span>Güven Skoru:</span>
                                  <span className="font-bold text-gray-800">%{predictionResult.confidence.toFixed(1)}</span>
                                </div>
                              </div>
                              <p className="text-xs text-center text-gray-600 p-3 bg-gray-50 rounded-md border">{predictionResult.explanation}</p>
                              <div className="mt-4 pt-4 border-t space-y-4 flex-1">
                                 {predictionResult.probabilities && (
                                    <div>
                                      <h4 className="text-xs font-bold mb-2">Olasılık Dağılımı</h4>
                                      <ResponsiveContainer width="100%" height={150}>
                                        <PieChart>
                                          <Pie data={predictionResult.probabilities} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={60} label>
                                            {predictionResult.probabilities.map((entry, index) => <Cell key={`cell-${index}`} fill={entry.color} />)}
                                          </Pie>
                                          <RechartsTooltip />
                                          <Legend />
                                        </PieChart>
                                      </ResponsiveContainer>
                                    </div>
                                 )}
                                 {predictionResult.decisionPath && (
                                    <div>
                                      <h4 className="text-xs font-bold mb-2">Karar Yolu</h4>
                                      <div className="space-y-1">
                                        {predictionResult.decisionPath.map((step, i) => (
                                          <div key={i} className={`flex items-center gap-2 text-xs p-1.5 rounded ${step.active ? 'bg-teal-50 font-semibold' : 'opacity-60'}`}>
                                             <GitGraph size={14} className="text-gray-400"/>
                                             <span>{step.node}</span>
                                             <span className="text-gray-500">{step.decision}</span>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                 )}
                                 {predictionResult.calculationLog && (
                                    <div>
                                      <h4 className="text-xs font-bold mb-2">Hesaplama Adımları</h4>
                                      <pre className="text-xs p-2 bg-gray-800 text-green-400 rounded-md font-mono h-24 overflow-y-auto">{predictionResult.calculationLog.join('\n')}</pre>
                                    </div>
                                 )}
                              </div>
                            </>
                         ) : (
                           <div className="flex-1 flex flex-col items-center justify-center text-gray-400 text-center">
                              <BrainCircuit size={40} className="mb-2 opacity-50"/>
                              <p className="text-sm">Model yanıtı burada görünecek...</p>
                           </div>
                         )}
                      </div>
                  </div>
                )}
             </div>
          </div>
        </div>
      )}
      
      {showStatsModal && (
         <div className="fixed inset-0 bg-black/40 z-50 flex justify-center items-center p-4" onClick={() => setShowStatsModal(false)}>
            <div className="bg-white rounded-2xl shadow-xl w-full max-w-4xl max-h-[90vh] flex flex-col" onClick={e => e.stopPropagation()}>
               <div className="p-4 border-b flex justify-between items-center">
                  <h3 className="font-bold text-lg">Veri Seti İstatistikleri</h3>
                  <button onClick={() => setShowStatsModal(false)} className="p-2 text-gray-400 hover:bg-gray-100 rounded-full"><X size={20}/></button>
               </div>
               <div className="overflow-y-auto p-4">
                  <table className="w-full text-xs text-left">
                     <thead className="text-gray-500 uppercase"><tr>
                        <th className="p-2">Kolon</th><th className="p-2">Tip</th>
                        {syntheticStats.length > 0 ? <>
                          <th className="p-2">Ortalama (Kaynak/Sentetik)</th>
                          <th className="p-2">Std. Sapma (Kaynak/Sentetik)</th>
                          <th className="p-2">Dağılım (Kaynak/Sentetik)</th>
                        </> : <>
                          <th className="p-2">Ortalama</th>
                          <th className="p-2">Std. Sapma</th>
                          <th className="p-2">Dağılım</th>
                        </>}
                     </tr></thead>
                     <tbody>
                        {datasetStats.map((stat, i) => {
                           const synStat = syntheticStats.find(s => s.name === stat.name);
                           return (
                              <tr key={i} className="border-t">
                                 <td className="p-2 font-bold">{stat.name}</td>
                                 <td className="p-2"><span className={`px-2 py-0.5 rounded-full text-xs ${stat.type === 'Sayısal' ? 'bg-blue-100 text-blue-800' : 'bg-purple-100 text-purple-800'}`}>{stat.type}</span></td>
                                 {synStat ? (
                                    <>
                                      <td className="p-2 font-mono"><div>{stat.mean ?? 'N/A'}</div><div className="text-teal-600">{synStat.mean ?? 'N/A'}</div></td>
                                      <td className="p-2 font-mono"><div>{stat.stdDev ?? 'N/A'}</div><div className="text-teal-600">{synStat.stdDev ?? 'N/A'}</div></td>
                                      <td className="p-2"><div>{stat.distribution ?? stat.min+' - '+stat.max}</div><div className="text-teal-600">{synStat.distribution ?? synStat.min+' - '+synStat.max}</div></td>
                                    </>
                                 ) : (
                                     <>
                                      <td className="p-2 font-mono">{stat.mean ?? 'N/A'}</td>
                                      <td className="p-2 font-mono">{stat.stdDev ?? 'N/A'}</td>
                                      <td className="p-2">{stat.distribution ?? stat.min+' - '+stat.max}</td>
                                    </>
                                 )}
                              </tr>
                           )
                        })}
                     </tbody>
                  </table>
               </div>
            </div>
         </div>
      )}
    </div>
  );
}
