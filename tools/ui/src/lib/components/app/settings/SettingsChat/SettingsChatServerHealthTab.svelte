<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import { RefreshCw } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import SettingsGroup from '$lib/components/app/settings/SettingsGroup.svelte';
	import { API_HEALTH } from '$lib/constants/api-endpoints';
	import { apiFetchWithParams } from '$lib/utils/api-fetch';
	import type { ApiServerHealth } from '$lib/types/api';

	const POLL_INTERVAL_MS = 5000;

	let health = $state<ApiServerHealth | null>(null);
	let error = $state<string | null>(null);
	let loading = $state(false);
	let updatedAt = $state<Date | null>(null);
	let timer: ReturnType<typeof setInterval> | undefined;

	async function refresh() {
		if (loading) return;
		loading = true;
		try {
			health = await apiFetchWithParams<ApiServerHealth>(API_HEALTH, {}, { authOnly: true });
			error = null;
			updatedAt = new Date();
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			loading = false;
		}
	}

	onMount(() => {
		void refresh();
		timer = setInterval(() => void refresh(), POLL_INTERVAL_MS);
	});

	onDestroy(() => clearInterval(timer));

	function fmtBytes(n: number | undefined): string {
		if (typeof n !== 'number' || n < 0) return '—';
		const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
		let i = 0;
		let v = n;
		while (v >= 1024 && i < units.length - 1) {
			v /= 1024;
			i++;
		}
		return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
	}

	function fmtDuration(s: number | undefined): string {
		if (typeof s !== 'number' || s <= 0) return '—';
		if (s < 60) return `${Math.round(s)} s`;
		if (s < 3600) return `${Math.round(s / 60)} min`;
		return `${(s / 3600).toFixed(1)} h`;
	}

	function fmtUptime(s: number | undefined): string {
		if (typeof s !== 'number' || s < 0) return '—';
		const d = Math.floor(s / 86400);
		const h = Math.floor((s % 86400) / 3600);
		const m = Math.floor((s % 3600) / 60);
		if (d > 0) return `${d} d ${h} h ${m} min`;
		if (h > 0) return `${h} h ${m} min`;
		if (m > 0) return `${m} min ${Math.floor(s % 60)} s`;
		return `${Math.floor(s)} s`;
	}

	function fmtTps(tps: number | undefined, tokens: number | undefined): string {
		if (typeof tps !== 'number' || !tokens) return '— (no requests yet)';
		return `${tps.toFixed(tps < 100 ? 2 : 1)} t/s`;
	}

	function fmtCount(n: number | undefined): string {
		return typeof n === 'number' && n >= 0 ? n.toLocaleString() : '—';
	}

	function pct(part: number | undefined, total: number | undefined): number | null {
		if (typeof part !== 'number' || typeof total !== 'number' || part < 0 || total <= 0)
			return null;
		return Math.min(100, (part / total) * 100);
	}

	let kvPct = $derived(pct(health?.kv?.cells_used, health?.kv?.cells_total));
	let diskPct = $derived(pct(health?.disk_cache?.bytes, health?.disk_cache?.budget_bytes));
	let lookups = $derived((health?.disk_cache?.hits ?? 0) + (health?.disk_cache?.misses ?? 0));
	let modelName = $derived(health?.model ? health.model.split('/').pop() : '—');
</script>

{#snippet row(label: string, value: string)}
	<div class="flex items-baseline justify-between gap-4 py-1.5 text-sm">
		<span class="text-muted-foreground">{label}</span>
		<span class="text-right font-mono tabular-nums">{value}</span>
	</div>
{/snippet}

{#snippet bar(value: number | null)}
	{#if value !== null}
		<div class="mt-1 mb-2 h-1.5 w-full overflow-hidden rounded-full bg-muted">
			<div
				class="h-full rounded-full bg-primary transition-all"
				style="width: {value}%"
			></div>
		</div>
	{/if}
{/snippet}

<div class="space-y-8">
	<div class="flex items-center justify-between gap-4">
		<p class="text-sm text-muted-foreground">
			{#if error}
				<span class="text-destructive">Unable to reach /health: {error}</span>
			{:else if updatedAt}
				Live from <code>/health</code>, refreshed every {POLL_INTERVAL_MS / 1000} s · last update
				{updatedAt.toLocaleTimeString()}
			{:else}
				Loading…
			{/if}
		</p>
		<Button variant="outline" size="sm" onclick={() => void refresh()} disabled={loading}>
			<RefreshCw class="h-3 w-3 {loading ? 'animate-spin' : ''}" />
			Refresh
		</Button>
	</div>

	{#if health}
		<SettingsGroup title="Server">
			<div class="divide-y divide-border/30">
				{@render row('Status', health.status ?? '—')}
				{@render row('Model', modelName ?? '—')}
				{@render row('Uptime', fmtUptime(health.uptime_s))}
				{@render row(
					'Slots (processing / total)',
					`${fmtCount(health.slots?.processing)} / ${fmtCount(health.slots?.total)}`
				)}
				{@render row('Idle slots', fmtCount(health.slots?.idle))}
				{@render row('Deferred requests', fmtCount(health.queue_deferred))}
			</div>
		</SettingsGroup>

		{#if health.speed}
			<SettingsGroup title="Average inference speed">
				<div class="divide-y divide-border/30">
					{@render row(
						'Decode',
						fmtTps(health.speed.decode_tps, health.speed.decode_tokens)
					)}
					{@render row(
						'Prefill',
						fmtTps(health.speed.prefill_tps, health.speed.prefill_tokens)
					)}
					{@render row('Completed requests', fmtCount(health.speed.requests))}
					{@render row(
						'Tokens generated / prefilled',
						`${fmtCount(health.speed.decode_tokens)} / ${fmtCount(health.speed.prefill_tokens)}`
					)}
				</div>
				<p class="mt-3 text-xs text-muted-foreground">
					Token-weighted averages since the server started. Prefill counts only prompt
					tokens that were computed, not ones reused from the cache. Decode is the speed
					of each request's stream, including accepted speculative tokens.
				</p>
			</SettingsGroup>
		{/if}

		{#if health.kv}
			<SettingsGroup title="KV cache">
				<div>
					{@render row(
						'Cells used / total',
						`${fmtCount(health.kv.cells_used)} / ${fmtCount(health.kv.cells_total)}${kvPct !== null ? ` (${kvPct.toFixed(1)}%)` : ''}`
					)}
					{@render bar(kvPct)}
				</div>
			</SettingsGroup>
		{/if}

		{#if health.disk_cache}
			<SettingsGroup title="Disk prompt cache">
				{#if !health.disk_cache.enabled}
					<p class="text-sm text-muted-foreground">
						Disabled. Start the server with <code>--cache-disk</code> to enable it.
					</p>
				{:else}
					<div class="divide-y divide-border/30">
						<div>
							{@render row(
								'Hit rate',
								lookups > 0
									? `${((health.disk_cache.hit_rate ?? 0) * 100).toFixed(1)}%`
									: '— (no lookups yet)'
							)}
							{@render bar(
								lookups > 0 ? (health.disk_cache.hit_rate ?? 0) * 100 : null
							)}
						</div>
						{@render row(
							'Hits / misses',
							`${fmtCount(health.disk_cache.hits)} / ${fmtCount(health.disk_cache.misses)}`
						)}
						{@render row('Entries', fmtCount(health.disk_cache.entries))}
						<div>
							{@render row(
								'Size / budget',
								`${fmtBytes(health.disk_cache.bytes)} / ${fmtBytes(health.disk_cache.budget_bytes)}`
							)}
							{@render bar(diskPct)}
						</div>
						{@render row(
							'Oldest entry',
							fmtDuration(health.disk_cache.oldest_entry_age_s)
						)}
						{@render row(
							'Entry TTL',
							health.disk_cache.ttl_seconds === 0
								? 'never expires'
								: fmtDuration(health.disk_cache.ttl_seconds)
						)}
						{@render row(
							'Kept across restarts',
							health.disk_cache.kept ? 'yes' : 'no'
						)}
						{@render row(
							'Request rate',
							typeof health.disk_cache.req_rate_ema === 'number'
								? `${health.disk_cache.req_rate_ema.toFixed(3)} req/s`
								: '—'
						)}
						{#if (health.disk_cache.foreign_entries ?? 0) > 0}
							{@render row(
								'Foreign entries',
								fmtCount(health.disk_cache.foreign_entries)
							)}
						{/if}
					</div>
					<p class="mt-3 text-xs text-muted-foreground">
						The disk cache is cleared when the server stops. Hits are counted when a
						prompt evicted from RAM is restored from disk.
					</p>
				{/if}
			</SettingsGroup>
		{/if}

		<details class="text-sm">
			<summary class="cursor-pointer text-muted-foreground">Raw response</summary>
			<pre class="mt-2 overflow-x-auto rounded-md bg-muted p-3 text-xs">{JSON.stringify(
					health,
					null,
					2
				)}</pre>
		</details>
	{/if}
</div>
