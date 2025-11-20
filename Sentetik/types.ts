
export interface DataRow {
  [key: string]: string | number | boolean | null;
}

export interface Dataset {
  name: string;
  data: DataRow[];
  columns: string[];
  sourceType?: 'UPLOAD' | 'SERVER';
}

export interface ModelInfo {
  id: string;
  name: string;
  type: string;
  description: string;
  example: string;
}

export interface AnalysisReport {
  id: string;
  date: string;
  datasetName: string;
  targetColumn: string;
  analysisType: string;
  modelUsed: string;
  accuracy: number;
  insights: string;
  chartData: { name: string; value: number }[];
  // Feature columns for simulation
  featureColumns?: string[]; 
  // Snapshot fields for editing/restoring state
  sourceDataSnapshot?: Dataset;
  syntheticDataSnapshot?: Dataset;
  configVariance?: number;
  configAccuracy?: number;
}

export interface PredictionResult {
  predictedValue: string | number;
  confidence: number;
  explanation: string;
  // Visualizations
  calculationLog: string[];
  probabilities?: { name: string, value: number, color: string }[];
  decisionPath?: { node: string, decision: string, active: boolean }[];
}

export interface UserSettings {
  ldapServer?: string;
  ldapPort?: string;
}

export interface ColumnStats {
  name: string;
  type: string;
  isInteger?: boolean; // Added for strict type checking
  min?: number;
  max?: number;
  uniqueCount?: number;
  mean?: number;
  stdDev?: number;
  distribution?: string;
  sampleValues: string;
  logicDescription: string;
}

export enum ViewMode {
  GRID = 'GRID',
  LIST = 'LIST'
}

export enum AnalysisType {
  REGRESSION = 'Regresyon',
  CLASSIFICATION = 'Sınıflandırma',
  CLUSTERING = 'Kümeleme',
  FORECASTING = 'Tahminleme'
}
