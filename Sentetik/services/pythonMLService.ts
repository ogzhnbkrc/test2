import { DataRow, PredictionResult } from "../types";

// This service is now a PURE API CLIENT.
// It ONLY communicates with the Python backend.
// All client-side fallbacks for training and generation have been removed
// to prevent "fake ML" simulations.

export class PythonMLEngine {
    private static API_URL = "http://localhost:8000";

    static async checkHealth(): Promise<boolean> {
        try {
            // Use a short timeout to avoid long waits on startup
            const res = await fetch(`${this.API_URL}/`, { signal: AbortSignal.timeout(1000) });
            return res.ok;
        } catch (e) {
            return false;
        }
    }

    static async generateSyntheticData(
        dataset: DataRow[]
    ): Promise<{ success: boolean, data: DataRow[] }> {
        try {
            const response = await fetch(`${this.API_URL}/generate_synthetic`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ dataset })
            });
            if (!response.ok) {
                const errorBody = await response.text();
                throw new Error(`Backend SDV Error: ${errorBody}`);
            }
            const result = await response.json();
            return { success: true, ...result };
        } catch (e) {
            console.error("generateSyntheticData Error:", e);
            throw e; // Re-throw the error to be handled by the UI
        }
    }

    static async train(
        dataset: DataRow[],
        targetColumn: string,
        modelId: string
    ): Promise<{ accuracy: number, featureImportance: any[], insights: string }> {
        try {
            const response = await fetch(`${this.API_URL}/train`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ dataset, target_column: targetColumn, model_id: modelId })
            });
            if (!response.ok) {
                 const errorBody = await response.text();
                 throw new Error(`Backend Training Error: ${errorBody}`);
            }
            return await response.json();
        } catch(e) {
             console.error("train Error:", e);
             throw e;
        }
    }

    static async predict(
        modelId: string,
        inputs: { [key: string]: any },
        targetColumn: string
    ): Promise<PredictionResult> {
         try {
             const response = await fetch(`${this.API_URL}/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ inputs, target_column: targetColumn, model_id: modelId })
            });
            if (!response.ok) {
                const errorBody = await response.text();
                throw new Error(`Backend Prediction Error: ${errorBody}`);
            }
            return await response.json();
        } catch (e) {
            console.error("predict Error:", e);
            // Although other fallbacks are removed, prediction can still fallback for demo purposes
            // if the server goes down *after* training.
            console.warn("Backend offline, falling back to simple client-side prediction.");
            return {
                predictedValue: "N/A",
                confidence: 0,
                explanation: "Python sunucusu çevrimdışı olduğu için tahmin yapılamadı.",
                calculationLog: ["Bağlantı hatası."]
            };
        }
    }
}
