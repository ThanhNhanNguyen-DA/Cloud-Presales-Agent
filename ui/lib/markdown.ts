type Node = { type: string; value?: string; children?: Node[] };

/**
 * remark plugin: <br> variants become line breaks (LLMs use them in table cells). Every other
 * HTML tag stays plain text: react-markdown never turns raw HTML into elements by default.
 */
export function remarkBr() {
  return function visit(node: Node): void {
    node.children = node.children?.flatMap((child): Node[] => {
      if (child.type !== "html") {
        visit(child);
        return [child];
      }
      return child.value!.split(/(<br\s*\/?\s*>)/i).filter(Boolean).map((part) =>
        /^<br/i.test(part) ? { type: "break" } : { type: "text", value: part });
    });
  };
}
