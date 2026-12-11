export interface ReasoningEffortLevel {
	value: string;
	label: string;
	isOff?: boolean;
	hasInfo?: boolean;
	/** 0o: a level named by the chat template (sent as reasoning_effort, no token budget) */
	templateLevel?: boolean;
}
