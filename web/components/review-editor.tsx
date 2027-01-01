"use client";

import { Activity, FileText, Pill as PillIcon, ScrollText } from "lucide-react";
import { useEffect, useState, useTransition } from "react";
import { redetect, savePrescription, updateUtterance } from "@/app/actions";
import { RX_SECTIONS } from "@/lib/rx";
import { bmi, textDir } from "@/lib/format";
import type { Role, RxItem, RxKind, Utterance, Vitals } from "@/lib/types";
import { Spinner } from "./submit-button";
import { TranscriptLine } from "./transcript";
import { btn, linkBtn, Notice, Panel } from "./ui";

type Item = RxItem & { key: number };
let nextKey = 1;
const withKeys = (items: RxItem[]): Item[] => items.map((it) => ({ ...it, key: nextKey++ }));
const ROLES: Role[] = ["Doctor", "Patient", "?"];

/** Last change that can be undone (removing an item, or replacing the list by "Detect again"). */
type Undo = { text: string; items: Item[] } | null;

export function ReviewEditor({
  sessionId,
  utterances: initialUtterances,
  items: initialItems,
  vitals: initialVitals,
  labels,
  saved,
  patientCard,
}: {
  sessionId: number;
  utterances: Utterance[];
  items: RxItem[];
  vitals: Vitals;
  labels: boolean;
  saved: boolean;
  patientCard?: React.ReactNode;
}) {
  const [utterances, setUtterances] = useState(initialUtterances);
  const [items, setItems] = useState(() => withKeys(initialItems));
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const [transcriptChanged, setTranscriptChanged] = useState(false);
  const [message, setMessage] = useState("");
  const [undo, setUndo] = useState<Undo>(null);
  const [vitals, setVitals] = useState<Vitals>(initialVitals);
  const [saving, setSaving] = useState<"draft" | "confirm" | null>(null);
  const [detecting, startDetect] = useTransition();
  const [, startSave] = useTransition();

  // The undo offer disappears after a few seconds, so it can never undo later edits by surprise.
  useEffect(() => {
    if (!undo) return;
    const t = setTimeout(() => setUndo(null), 8000);
    return () => clearTimeout(t);
  }, [undo]);

  const of = (...kinds: RxKind[]) => items.filter((it) => kinds.includes(it.kind));
  const update = (key: number, change: Partial<RxItem>) =>
    setItems((list) => list.map((it) => (it.key === key ? { ...it, ...change } : it)));
  const remove = (key: number) => {
    const it = items.find((x) => x.key === key);
    setUndo({ text: `Removed ${it?.name || "item"}.`, items });
    setItems((list) => list.filter((x) => x.key !== key));
  };
  const add = (kind: RxKind, name = "") =>
    setItems((list) => [...list, { kind, name, detail: "", included: true, key: nextKey++ }]);

  function setRole(u: Utterance, role: Role) {
    setUtterances((list) => list.map((x) => (x.id === u.id ? { ...x, role } : x)));
    setTranscriptChanged(true);
    updateUtterance(u.id, { role });
  }

  function saveText(u: Utterance) {
    const text = draft.trim();
    setUtterances((list) => (text ? list.map((x) => (x.id === u.id ? { ...x, text } : x)) : list.filter((x) => x.id !== u.id)));
    setEditing(null);
    setTranscriptChanged(true);
    updateUtterance(u.id, { text });
  }

  function detectAgain() {
    startDetect(async () => {
      const res = await redetect(sessionId);
      if (res.items) {
        setUndo({ text: "Prescription detected again from the transcript.", items });
        setItems(withKeys(res.items));
        setVitals((v) => ({ ...res.vitals, ...Object.fromEntries(Object.entries(v).filter(([, x]) => x)) }));
        setTranscriptChanged(false);
        setMessage("");
      } else setMessage(res.error ?? "Could not detect the prescription. Your list below is unchanged.");
    });
  }

  function save(confirmSave: boolean) {
    setSaving(confirmSave ? "confirm" : "draft");
    startSave(async () => {
      try {
        await savePrescription(sessionId, items, confirmSave, vitals);
      } catch (e) {
        // redirect() also lands here in some versions; only a real error carries a message for the user
        if (!String(e).includes("NEXT_REDIRECT")) {
          setMessage("Saving failed; nothing was lost. Please try again.");
          setSaving(null);
        } else throw e;
      }
    });
  }

  const ticked = (kind: RxKind) => items.filter((it) => it.kind === kind && it.included && it.name.trim()).length;
  const addedSuggestions = ticked("suggestion");
  const summary = [
    [ticked("medicine") + addedSuggestions, "medicine"],
    [ticked("test"), "test"],
    [ticked("diet") + ticked("lifestyle") + ticked("followup") + ticked("advice"), "instruction"],
  ]
    .filter(([n]) => n)
    .map(([n, w]) => `${n} ${w}${n === 1 ? "" : "s"}`)
    .join(", ");

  return (
    <div className="flex flex-col gap-4">
      <div className="grid gap-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        {/* The prescription comes first on small screens: it is what the doctor has to confirm. */}
        <div className="order-1 flex flex-col gap-4 md:order-2">
          {patientCard}
          <VitalsPanel vitals={vitals} onChange={setVitals} />
          <Panel
            title={labels ? "Prescription · from your lines" : "Prescription"}
            icon={<PillIcon />}
            action={
              <button onClick={detectAgain} disabled={detecting} className={linkBtn}>
                {detecting ? "Detecting… (up to a minute)" : transcriptChanged ? "Transcript changed: detect again" : "Detect again"}
              </button>
            }
          >
            {message && <p className="mb-3 text-sm text-rec">{message}</p>}

            {RX_SECTIONS.map((sec) => (
              <Group key={sec.kind} label={sec.label} empty={!of(sec.kind).length} onAdd={sec.layout === "chips" ? undefined : () => add(sec.kind)} addLabel={sec.add}>
                {sec.layout === "chips" ? (
                  <div className="flex flex-wrap gap-1.5">
                    {of(sec.kind).map((it) => (
                      <span key={it.key} className="inline-flex items-center rounded-full bg-accent-soft pl-3 text-sm font-medium text-accent ring-1 ring-inset ring-accent/20">
                        {it.name}
                        <button
                          onClick={() => remove(it.key)}
                          aria-label={`Remove ${it.name}`}
                          className="flex h-11 w-11 items-center justify-center rounded-full text-accent hover:text-rec"
                        >
                          ×
                        </button>
                      </span>
                    ))}
                    <AddChip label={sec.add} placeholder={sec.placeholder} onAdd={(name) => add(sec.kind, name)} />
                  </div>
                ) : (
                  of(sec.kind).map((it) => (
                    <Row
                      key={it.key}
                      it={it}
                      update={update}
                      remove={remove}
                      namePlaceholder={sec.placeholder}
                      detailPlaceholder={sec.detail}
                      sentence={sec.layout === "text"}
                    />
                  ))
                )}
              </Group>
            ))}
          </Panel>

          {of("suggestion").length > 0 && (
            <Panel title="Patient asked for (not added)" icon={<FileText />}>
              <p className="-mt-1 mb-2 text-xs text-ink-3">Tick one to add it to the prescription.</p>
              {of("suggestion").map((it) => (
                <label key={it.key} className="flex min-h-11 cursor-pointer items-center gap-3 text-sm">
                  <input
                    type="checkbox"
                    checked={it.included}
                    onChange={(e) => update(it.key, { included: e.target.checked })}
                    className="h-5 w-5 accent-teal-600"
                  />
                  <span className="font-medium">{it.name}</span>
                  {it.detail && <span className="text-ink-3">{it.detail}</span>}
                </label>
              ))}
            </Panel>
          )}
        </div>

        <Panel
          title="Transcript"
          icon={<ScrollText />}
          className="order-2 md:order-1"
          action={<span className="text-xs text-ink-3">{labels ? "Fix a speaker or a line if needed" : "Fix a line if needed"}</span>}
        >
          <div className="max-h-[70vh] space-y-3 overflow-y-auto pr-1">
            {utterances.length === 0 && <p className="py-10 text-center text-sm text-ink-3">No speech was transcribed.</p>}
            {utterances.map((u) => (
              <TranscriptLine key={u.id} u={u}>
                {editing === u.id ? (
                  <div className="mt-1">
                    <textarea
                      dir={draft ? textDir(draft) : "auto"}
                      value={draft}
                      onChange={(e) => setDraft(e.target.value)}
                      rows={3}
                      autoFocus
                      aria-label="Correct this line"
                      className="urdu w-full rounded-xl border border-line bg-surface p-2.5 text-[17px]"
                    />
                    <p className="text-xs text-ink-3">Leave it empty to delete the line.</p>
                    <div className="mt-1 flex justify-end gap-2">
                      <button onClick={() => setEditing(null)} className={btn.ghost}>
                        Cancel
                      </button>
                      <button onClick={() => saveText(u)} className={btn.primary}>
                        Save line
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <p dir={textDir(u.text)} className="urdu text-[17px]">
                      {u.text}
                    </p>
                    <div className="mt-1 flex flex-wrap items-center justify-end gap-1 text-xs">
                      {labels && (
                        <div role="radiogroup" aria-label="Who spoke" className="flex rounded-full bg-muted p-0.5 ring-1 ring-inset ring-line">
                          {ROLES.map((r) => (
                            <button
                              key={r}
                              role="radio"
                              aria-checked={u.role === r}
                              onClick={() => setRole(u, r)}
                              className={`min-h-11 rounded-full px-3 ${u.role === r ? "bg-surface font-medium text-ink shadow-card ring-1 ring-line" : "text-ink-3 hover:text-ink"}`}
                            >
                              {r === "?" ? "Unclear" : r}
                            </button>
                          ))}
                        </div>
                      )}
                      <button
                        onClick={() => {
                          setEditing(u.id);
                          setDraft(u.text);
                        }}
                        className="min-h-11 rounded-full px-3 text-ink-2 underline underline-offset-4 hover:text-ink"
                      >
                        Edit text
                      </button>
                    </div>
                  </>
                )}
              </TranscriptLine>
            ))}
          </div>
        </Panel>
      </div>

      {undo && (
        <div className="fixed inset-x-4 bottom-36 z-30 mx-auto flex max-w-md items-center justify-between gap-3 rounded-xl bg-ink px-4 py-2 text-sm text-white shadow-lg md:bottom-8">
          <span>{undo.text}</span>
          <span className="flex items-center">
            <button
              onClick={() => {
                setItems(undo.items);
                setUndo(null);
              }}
              className="min-h-11 px-2 font-semibold underline underline-offset-4"
            >
              Undo
            </button>
            <button onClick={() => setUndo(null)} aria-label="Dismiss" className="flex h-11 w-11 items-center justify-center text-white/70">
              ×
            </button>
          </span>
        </div>
      )}

      {/* Final step, at the end of the page: what will be saved, and the action that saves it. */}
      <div className="sticky bottom-16 z-10 -mx-4 border-t border-line bg-surface/90 px-4 py-3 backdrop-blur-md md:bottom-4 md:mx-0 md:rounded-2xl md:border md:p-3 md:pl-5 md:shadow-lift">
        {saved && (
          <div className="mb-3">
            <Notice tone="info" title="This prescription was already saved.">Changes replace the saved version.</Notice>
          </div>
        )}
        <div className="flex flex-wrap items-center justify-end gap-2">
          <p className="mr-auto hidden text-sm text-ink-2 sm:block">
            {summary ? `Will save ${summary}.` : "Nothing is ticked yet."}
          </p>
          {!saved && (
            <button onClick={() => save(false)} disabled={saving !== null} className={`${btn.secondary} flex-1 sm:flex-none`}>
              {saving === "draft" && <Spinner />}
              {saving === "draft" ? "Saving…" : "Save draft"}
            </button>
          )}
          <button onClick={() => save(true)} disabled={saving !== null} className={`${btn.primary} flex-1 sm:flex-none sm:min-w-48`}>
            {saving === "confirm" && <Spinner />}
            {saving === "confirm" ? "Saving…" : saved ? "Save changes" : "Confirm and save"}
          </button>
        </div>
      </div>
    </div>
  );
}

function Group({
  label,
  children,
  empty,
  onAdd,
  addLabel,
}: {
  label: string;
  children: React.ReactNode;
  empty?: boolean;
  onAdd?: () => void;
  addLabel?: string;
}) {
  return (
    <div className="mb-5 last:mb-0">
      <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-ink-3">{label}</h3>
      <div className="space-y-1">{children}</div>
      {empty && onAdd && <p className="text-sm text-ink-3">None found in the conversation.</p>}
      {onAdd && (
        <button onClick={onAdd} className={`${linkBtn} mt-0.5`}>
          + {addLabel}
        </button>
      )}
    </div>
  );
}

function Row({
  it,
  update,
  remove,
  namePlaceholder,
  detailPlaceholder,
  sentence = false,
}: {
  it: Item;
  update: (key: number, change: Partial<RxItem>) => void;
  remove: (key: number) => void;
  namePlaceholder: string;
  detailPlaceholder?: string;
  sentence?: boolean; // advice written as a sentence (often Urdu): one wide field
}) {
  const input = "h-11 min-w-0 rounded-md border border-transparent bg-transparent px-2 text-sm hover:border-line focus:border-ink-3 focus:outline-none";
  return (
    <div className={`grid grid-cols-[2.75rem_1fr_2.75rem] items-center rounded-lg ${it.included ? "" : "opacity-50"}`}>
      <label className="flex h-11 w-11 cursor-pointer items-center justify-center">
        <input
          type="checkbox"
          checked={it.included}
          onChange={(e) => update(it.key, { included: e.target.checked })}
          aria-label={`Include ${it.name || namePlaceholder}`}
          className="h-5 w-5 accent-teal-600"
        />
      </label>
      <input
        dir={sentence && it.name ? textDir(it.name) : "auto"}
        value={it.name}
        onChange={(e) => update(it.key, { name: e.target.value })}
        placeholder={namePlaceholder}
        autoFocus={!it.name}
        className={`${input} w-full ${detailPlaceholder ? "font-medium" : ""} ${sentence ? "urdu-input" : ""}`}
      />
      <button
        onClick={() => remove(it.key)}
        aria-label={`Remove ${it.name || namePlaceholder}`}
        className="flex h-11 w-11 items-center justify-center rounded-md text-lg text-ink-3 hover:bg-rec/5 hover:text-rec"
      >
        ×
      </button>
      {/* dose and timing on their own line, so they are never cut off */}
      {detailPlaceholder && (
        <input
          dir="auto"
          value={it.detail}
          onChange={(e) => update(it.key, { detail: e.target.value })}
          placeholder={detailPlaceholder}
          aria-label={`${it.name || namePlaceholder}: ${detailPlaceholder}`}
          className={`${input} col-start-2 -mt-1 w-full text-ink-2`}
        />
      )}
    </div>
  );
}

function AddChip({ onAdd, label, placeholder }: { onAdd: (name: string) => void; label: string; placeholder: string }) {
  const [value, setValue] = useState("");
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (value.trim()) onAdd(value.trim());
        setValue("");
      }}
    >
      <input
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder={`+ ${label}`}
        title={`${placeholder}; press Enter to add`}
        aria-label={label}
        dir="auto"
        className="h-11 w-36 rounded-full border border-dashed border-line px-3 text-sm focus:w-48 focus:border-ink-3 focus:outline-none"
      />
    </form>
  );
}

const VITAL_FIELDS: { key: keyof Vitals; label: string; placeholder: string }[] = [
  // Placeholders show the unit only: sample numbers (120/80, 72) looked like measured values.
  { key: "bp", label: "B.P", placeholder: "mmHg" },
  { key: "pulse", label: "Pulse", placeholder: "/min" },
  { key: "temp", label: "Temp", placeholder: "°F" },
  { key: "rr", label: "R.R.", placeholder: "/min" },
  { key: "height", label: "Height", placeholder: "ft in / cm" },
  { key: "weight", label: "Weight", placeholder: "kg" },
];

/** The vitals row of the prescription slip. BMI is worked out from height and weight. */
function VitalsPanel({ vitals, onChange }: { vitals: Vitals; onChange: (v: Vitals) => void }) {
  const b = bmi(vitals.height, vitals.weight);
  return (
    <Panel title="Vitals" icon={<Activity />}>
      <div className="grid grid-cols-3 gap-2 sm:grid-cols-4">
        {VITAL_FIELDS.map((f) => (
          <label key={f.key} className="min-w-0">
            <span className="mb-1 block text-xs text-ink-3">{f.label}</span>
            <input
              value={vitals[f.key] ?? ""}
              onChange={(e) => onChange({ ...vitals, [f.key]: e.target.value })}
              placeholder={f.placeholder}
              className="h-11 w-full min-w-0 rounded-lg border border-line bg-surface px-2.5 text-sm"
            />
          </label>
        ))}
        <div className="min-w-0">
          <span className="mb-1 block text-xs text-ink-3">BMI</span>
          <div className="flex h-11 items-center px-2 text-sm text-ink-2" title="From height and weight">
            {b || "—"}
          </div>
        </div>
      </div>
    </Panel>
  );
}
