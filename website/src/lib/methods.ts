// The surveyed methods, generated from the paper by sync_website.py (src/generated/methods.json).
import data from '../generated/methods.json';
import type { Fam } from './families';

export type Row = { label: string; e: string; m: string };
export type Card = { id: string; name: string; update: string; note: string; boundary: boolean };
export type Method = {
  id: string; name: string; html: string; y: number; fam: Fam; cite: string; url: string; title: string; venue: string;
  boundary: boolean; rows: Row[]; card?: { update: string; note: string };
};

export const methods = data.methods as Method[];
export const cards = data.cards as Record<Fam, Card[]> & { canon_cols: { title: string; cards: Card[] }[] };
export const byFam = (f: Fam) => methods.filter((m) => m.fam === f);
export const years = [...new Set(methods.map((m) => m.y))].sort((a, b) => a - b);
