import { fileURLToPath } from "node:url";

// Exercise the same source classes as the integration fixtures, even before a build.
export default {
  resolve: {
    alias: {
      "#respan-capture": fileURLToPath(new URL("./src/span03/watch-node.ts", import.meta.url)),
    },
  },
};
