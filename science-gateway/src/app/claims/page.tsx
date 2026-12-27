import PageShell from '@/components/PageShell';
import { SITE } from '@/lib/site';

export default function ClaimsPage() {
  return (
    <PageShell title="Scope" kicker="Contents">
      <section className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-5">
        <h2 className="text-lg font-semibold text-slate-900">Contents</h2>
        <p className="mt-3 text-slate-700">
          Model names, runners, and directory layout of the PanODE-Topic repository.
        </p>
      </section>
      <p>
        Code:{' '}
        <a href={SITE.github} className="text-indigo-800 underline-offset-2 hover:underline">
          {SITE.github.replace('https://', '')}
        </a>
      </p>
    </PageShell>
  );
}
