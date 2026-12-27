/**
 * Texts of the earlier PanODE-Topic page.
 */
export const SITE = {
  slug: 'PanODE-Topic',
  navTitle: 'PanODE-Topic',
  title: 'PanODE-Topic',
  kicker: 'Topic-FM · Dirichlet topic VAE',
  lead:
    'This repository implements Topic-FM and Pure-VAE model families for single-cell representation learning.',
  physicalObject:
    'A neural topic VAE with simplex topic proportions, a decoder β matrix, and optional flow-matching refinement.',
  primaryClaim:
    'The repository contains model code, benchmark runners, and evaluation utilities.',
  homepage: 'https://peterponyu.github.io/',
  scportal: 'https://peterponyu.github.io/scportal/',
  github: 'https://github.com/PeterPonyu/PanODE-Topic',
} as const;

export type BadgeConfig = {
  label: string;
  href?: string;
  enabled: boolean;
  disabledReason?: string;
};

export const BADGES = {
  code: {
    label: 'Code',
    href: SITE.github,
    enabled: true,
  } satisfies BadgeConfig,
  site: {
    label: 'Site',
    href: 'https://peterponyu.github.io/PanODE-Topic/',
    enabled: true,
  } satisfies BadgeConfig,
} as const;

export const ROUTES = [
  { href: '/results', label: 'Layout', number: '01', blurb: 'Directories of the repository.' },
  { href: '/methods', label: 'Run', number: '02', blurb: 'Topic-FM runners and default settings.' },
  { href: '/evidence', label: 'Models', number: '03', blurb: 'Topic-FM and Pure-VAE families.' },
  { href: '/claims', label: 'Scope', number: '04', blurb: 'Contents of the repository.' },
] as const;
